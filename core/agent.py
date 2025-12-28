from stable_baselines3 import PPO
from sb3_contrib import RecurrentPPO
import os

class TradingAgent:
    def __init__(self, env, model_type='PPO', policy='MlpPolicy', verbose=1, tensorboard_log="./tensorboard_log/"):
        self.env = env
        self.model_type = model_type
        self.policy = policy
        self.verbose = verbose
        self.tensorboard_log = tensorboard_log
        self.model = None

    def create_model(self, learning_rate=0.0003, n_steps=2048, ent_coef=0.0):
        if self.model_type == 'PPO':
            self.model = PPO(
                self.policy,
                self.env,
                verbose=self.verbose,
                tensorboard_log=self.tensorboard_log,
                learning_rate=learning_rate,
                n_steps=n_steps,
                ent_coef=ent_coef
            )
        elif self.model_type == 'RecurrentPPO':
            self.model = RecurrentPPO(
                "MlpLstmPolicy",
                self.env,
                verbose=self.verbose,
                tensorboard_log=self.tensorboard_log,
                learning_rate=learning_rate,
                n_steps=n_steps,
                ent_coef=ent_coef
            )
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
        return self.model

    def train(self, total_timesteps=10000):
        if self.model is None:
            raise ValueError("Model not created. Call create_model() first.")
        self.model.learn(total_timesteps=total_timesteps)
        return self.model

    def save(self, path):
        if self.model:
            self.model.save(path)

    def load(self, path):
        if self.model_type == 'PPO':
            self.model = PPO.load(path, env=self.env)
        elif self.model_type == 'RecurrentPPO':
            self.model = RecurrentPPO.load(path, env=self.env)
        return self.model
