import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from indicators import load_and_preprocess_data
from trading_env import ForexTradingEnv

def main():
    # Load and preprocess data
    df = load_and_preprocess_data("data/EURUSD_Candlestick_1_Hour_BID_01.07.2020-15.07.2023.csv")
    
    # Train/Test Split (80/20)
    split_idx = int(len(df) * 0.8)
    train_df = df.iloc[:split_idx]
    test_df = df.iloc[split_idx:]
    
    print(f"Total data length: {len(df)}")
    print(f"Training data length: {len(train_df)}")
    print(f"Testing data length: {len(test_df)}")

    # --- Traini1`ng Environment ---
    train_env = ForexTradingEnv(df=train_df,
                                window_size=30,
                                sl_options=[30, 60, 80],
                                tp_options=[30, 60, 80])
    
    train_vec_env = DummyVecEnv([lambda: train_env])
    
    # Define RL model (PPO)
    model = PPO(
        policy="MlpPolicy",
        env=train_vec_env,
        verbose=1,
        tensorboard_log="./tensorboard_log/"
    )
    
    # Train the model
    print("Starting training...")
    model.learn(total_timesteps=100000)
    model.save("model_eurusd")
    print("Model saved successfully!")
    
    # --- Evaluation Environment ---
    print("Starting evaluation on test data...")
    test_env = ForexTradingEnv(df=test_df,
                               window_size=30,
                               sl_options=[30, 60, 80],
                               tp_options=[30, 60, 80])
    
    test_vec_env = DummyVecEnv([lambda: test_env])
    
    obs = test_vec_env.reset()
    done = False
    equity_curve = []
    
    # Run evaluation until the environment says done
    while True:
        action, _states = model.predict(obs, deterministic=True)
        obs, rewards, done, info = test_vec_env.step(action)
        
        # Access equity from the unwrapped environment
        # For DummyVecEnv, envs is a list of environments
        current_equity = test_vec_env.envs[0].equity
        equity_curve.append(current_equity)
        
        if done[0]:
            break
    
    # Plot the final equity curve
    plt.figure(figsize=(10, 6))
    plt.plot(equity_curve, label='Equity (Test Set)')
    plt.title("Equity Curve during Evaluation")
    plt.xlabel("Time Steps")
    plt.ylabel("Equity")
    plt.legend()
    plt.show()


if __name__ == "__main__":
    main()