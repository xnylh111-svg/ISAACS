from typing import Any, Tuple, Optional, Dict
import numpy as np
from gym import spaces

from simulators.base_zs_env import BaseZeroSumEnv
from simulators.track import Track
from simulators.race_car.cost_bicycle5D import get_cost_and_done
from simulators.utils import get_obs


class RaceCarDstb5DEnv(BaseZeroSumEnv):
  """
  5D Race Car Environment with disturbances.
  State: [x, y, v, psi, delta]
    x, y: position in track frame
    v: velocity
    psi: yaw angle
    delta: steering angle
  Action:
    End-to-End mode: [accel, omega] (acceleration, steering rate)
    Hierarchical mode: [v_ref, psi_ref] (target velocity, target yaw)
  Disturbance: 5D, applied to each state derivative.
  """

  def __init__(self, cfg_env, cfg_agent, cfg_cost):
    super().__init__(cfg_env, cfg_agent)
    self.track = Track(cfg_env)
    self.cost_module = get_cost_and_done(self, cfg_cost)
    self.obs_type = cfg_env.obs_type
    self.obs_spec = np.array(cfg_env.obs_spec)
    self.reset_space = spaces.Box(
        low=np.array(cfg_env.reset_space)[:, 0],
        high=np.array(cfg_env.reset_space)[:, 1], dtype=np.float32
    )
    self.state = None
    self.step_keep_constraints = True

    # ===================================================================
    # NEW: Hierarchical Mode Setup
    # ===================================================================
    self.hierarchical_mode = hasattr(cfg_env, 'inner_loop_controller')
    if self.hierarchical_mode:
      print("\n[RaceCarDstb5DEnv] Hierarchical mode ENABLED. RL agent outputs [v_ref, psi_ref].")
      pd_cfg = cfg_env.inner_loop_controller
      self.kp_v = pd_cfg.kp_v
      self.kp_psi = pd_cfg.kp_psi
      self.kd_psi = pd_cfg.kd_psi
      
      # In hierarchical mode, the RL agent's action space is high-level.
      # The base class already sets up action_space_ctrl from config, which
      # for hierarchical configs now represents the [v_ref, psi_ref] space.
      # We still need the low-level space for clipping.
      self.action_space_ctrl_low_level = spaces.Box(
          low=np.array([-cfg_agent.a_max, -cfg_agent.omega_max]),
          high=np.array([cfg_agent.a_max, cfg_agent.omega_max]),
          dtype=np.float32
      )
    else:
      print("\n[RaceCarDstb5DEnv] End-to-End mode ENABLED. RL agent outputs [accel, omega].")
      # In end-to-end mode, action_space_ctrl is the low-level space.
      self.action_space_ctrl_low_level = self.action_space_ctrl

  def reset(self, init_state: Optional[np.ndarray] = None) -> np.ndarray:
    if init_state is not None:
      self.state = init_state.copy()
    else:
      self.state = self.agent.dyn.sample_state(self.reset_space.sample())
    self.cnt = 0
    return self.get_obs(self.state)

  def step(
      self, action: Dict[str, np.ndarray], cast_torch: bool = False
  ) -> Tuple[np.ndarray, float, bool, Dict]:
    if self.state is None:
      raise RuntimeError("You must call reset() before calling step().")

    # ===================================================================
    # MODIFIED: Interpret action based on mode
    # ===================================================================
    if self.hierarchical_mode:
      # 'action' is [v_ref, psi_ref] from the RL agent.
      v_ref, psi_ref = action['ctrl'][0], action['ctrl'][1]
      x, y, v, psi, delta = self.state

      # --- Inner-Loop PD Controller ---
      accel = self.kp_v * (v_ref - v)
      psi_dot = v * np.tan(delta) / self.agent.dyn.wheelbase
      psi_error = np.arctan2(np.sin(psi_ref - psi), np.cos(psi_ref - psi))
      omega = self.kp_psi * psi_error - self.kd_psi * psi_dot
      
      ctrl_low_level = np.array([accel, omega])
      ctrl_low_level = np.clip(
          ctrl_low_level, self.action_space_ctrl_low_level.low,
          self.action_space_ctrl_low_level.high
      )
      # --- End of Inner-Loop Controller ---
      
      # The original high-level action is kept for the critic.
      # The low-level action is used for dynamics.
      ctrl_clip = action['ctrl']
      dstb_clip = np.clip(
          action['dstb'], self.action_space_dstb.low,
          self.action_space_dstb.high
      )
      
      state_nxt, _, _ = self.agent.integrate_forward(
          state=self.state, control=ctrl_low_level, adversary=dstb_clip,
          **self.integrate_kwargs
      )

    else:
      # Original end-to-end mode
      self.cnt += 1
      state_nxt, ctrl_clip, dstb_clip = self.agent.integrate_forward(
          state=self.state, control=action['ctrl'], adversary=action['dstb'],
          **self.integrate_kwargs
      )
      ctrl_low_level = ctrl_clip

    state_cur = self.state.copy()
    self.state = state_nxt.copy()

    # The cost function needs the low-level control for w_accel and w_omega
    action_for_cost = {'ctrl': ctrl_low_level, 'dstb': dstb_clip}
    
    constraints = self.get_constraints(state_cur, action_for_cost, state_nxt)
    cost = self.get_cost(state_cur, action_for_cost, state_nxt, constraints)
    targets = self.get_target_margin(state_cur, action_for_cost, state_nxt)
    done, info = self.get_done_and_info(state_nxt, constraints, targets)

    obs = self.get_obs(state_nxt)
    if cast_torch:
      obs = torch.from_numpy(obs).to(torch.float32)

    info['ctrl_clip'] = ctrl_clip
    info['dstb_clip'] = dstb_clip
    info['low_level_ctrl'] = ctrl_low_level # Log the computed low-level control

    return obs, -cost, done, info

  def get_obs(self, state: np.ndarray) -> np.ndarray:
    return get_obs(self, state)

  def get_cost(
      self, state: np.ndarray, action: Dict, state_nxt: np.ndarray,
      constraints: Optional[Dict] = None
  ) -> float:
    return self.cost_module.get_cost(state, action, state_nxt, constraints)

  def get_constraints(
      self, state: np.ndarray, action: Dict, state_nxt: np.ndarray
  ) -> Dict:
    return self.cost_module.get_constraints(state, action, state_nxt)

  def get_target_margin(
      self, state: np.ndarray, action: Dict, state_nxt: np.ndarray
  ) -> Dict:
    return self.cost_module.get_target_margin(state, action, state_nxt)

  def get_done_and_info(
      self, state: np.ndarray, constraints: Dict, targets: Dict,
      final_only: bool = True, end_criterion: Optional[str] = None
  ) -> Tuple[bool, Dict]:
    if end_criterion is None:
      end_criterion = self.end_criterion
    return self.cost_module.get_done_and_info(
        state, self.cnt, constraints, targets, final_only, end_criterion
    )

  def get_constraints_all(
      self, states: np.ndarray, actions: Dict
  ) -> Dict[str, np.ndarray]:
    return self.cost_module.get_constraints_all(states, actions)

  def report(self):
    print(f"  Track length: {self.track.track_len}, width: {self.track.track_width}")
    print(f"  Timeout: {self.timeout}")
    self.agent.report()