"""Tests for integrated open-source SCvx guidance, 6-DOF RL Gym env, and FSM+PID baseline."""

import numpy as np
from ai_gnc.fsm_pid_controller import FSMPIDController
from ai_gnc.obs_spec import OBS_DIM
from ai_gnc.rocket_gym_env import RocketLanding6DOFEnv
from core.scvx_guidance import SCvxDescentGuidance


def test_scvx_gym_and_fsm_pid_integration() -> None:
    scvx = SCvxDescentGuidance(np.array([0.0, 0.0, -1.62]))
    a_cmd = scvx.compute_acceleration(np.array([20.0, -10.0, 50.0]), np.array([-2.0, 1.0, -25.0]))
    assert a_cmd.shape == (3,)
    assert np.all(np.isfinite(a_cmd))

    env = RocketLanding6DOFEnv("Moon")
    obs, _ = env.reset(seed=7)
    pid = FSMPIDController()
    for _ in range(10):
        action = pid.predict(obs)
        obs, reward, term, trunc, info = env.step(action)
        assert obs.shape == (OBS_DIM,)
        assert np.isfinite(reward)
        if term or trunc:
            break
