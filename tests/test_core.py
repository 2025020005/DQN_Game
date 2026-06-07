import unittest

import numpy as np

from flappy_dqn.agent import DQNAgent, ReplayBuffer
from flappy_dqn.env import FlappyBirdEnv


class EnvironmentTests(unittest.TestCase):
    def test_reset_and_step_shapes(self):
        env = FlappyBirdEnv(seed=1)
        state = env.reset()
        self.assertEqual(state.shape, (env.observation_size,))
        next_state, reward, done, info = env.step(0)
        self.assertEqual(next_state.shape, state.shape)
        self.assertIsInstance(reward, float)
        self.assertFalse(done)
        self.assertEqual(info["score"], 0)

    def test_ground_collision(self):
        env = FlappyBirdEnv(seed=1)
        env.bird_y = 0.99
        _, reward, done, _ = env.step(0)
        self.assertTrue(done)
        self.assertEqual(reward, -10.0)

    def test_seed_is_reproducible(self):
        first = FlappyBirdEnv(seed=7).reset()
        second = FlappyBirdEnv(seed=7).reset()
        np.testing.assert_array_equal(first, second)


class AgentTests(unittest.TestCase):
    def test_replay_buffer_wraps(self):
        replay = ReplayBuffer(capacity=3, state_size=2, seed=0)
        for i in range(5):
            state = np.asarray([i, i + 1], dtype=np.float32)
            replay.add(state, 0, 1.0, state, False)
        self.assertEqual(replay.size, 3)

    def test_baseline_and_improved_update_parameters(self):
        for improved in (False, True):
            agent = DQNAgent(
                6,
                2,
                improved=improved,
                batch_size=4,
                warmup_steps=4,
                target_update=10,
                seed=2,
            )
            before = agent.online.params["w1"].copy()
            for i in range(5):
                state = np.full(6, i / 10, dtype=np.float32)
                agent.observe(state, i % 2, 1.0, state + 0.01, i == 4)
            self.assertFalse(np.array_equal(before, agent.online.params["w1"]))


if __name__ == "__main__":
    unittest.main()
