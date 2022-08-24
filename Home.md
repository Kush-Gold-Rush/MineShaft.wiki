Welcome to the MineShaft wiki!

## Manual of Env
Currently the `ThetanArenaEnv` can be accessed with `from MineShaft import ThetanArenaEnv`

Switch to `develop` branch
```bash
git checkout develop
```

Install dependencies first
```bash
pip install -r requirements.txt
```

Check the `test.py` change PPO to other model or implement your own model if you want.
```py3
import time
# Here we will use agent PPO from stable_baselines3
# By changing PPO to SAC or other models allow you
# to train other models designed by OpenAI/Google
from stable_baselines3 import PPO

from MineShaft import ThetanArenaEnv

def main():
	# Here we start the game
	env = ThetanArenaEnv()
	# Wait to enter match
	env.enter_match()
	# env.enter_match(random_character=True)
	# PPO with MlpPolicy applied, can change to other model
	model = PPO("MlpPolicy", env, verbose=1)
	# Limit the learning to first 10,000 steps
	model.learn(total_timesteps=10_000)

	info = {'waiting': True}
	action = env.action_space.sample()
	# Set all default action to 0 before match entered
	action = action * 0
	# Allow agent to play 10,000 steps
	for i in range(10_000):
		start_time = time.time()
		if not info['waiting']:
			action, _states = model.predict(observation, deterministic=True)
		else:
			i -= 1
		observation, reward, done, info = env.step(action)
		if done:
			observation = env.reset()
		if time.time() - start_time < 0.9:
			try:
				time.sleep(0.1 - time.time() - start_time)
			except:
				pass

	env.close()


if __name__ == '__main__':
	main()
```

Run training and wait...
```bash
python test.py
```