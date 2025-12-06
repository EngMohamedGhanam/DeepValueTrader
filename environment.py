# modules/environment.py
import numpy as np

class Environment:
    def __init__(self, data, history_length=180):
        self.data = data.reset_index(drop=True)
        self.history_length = history_length

        # حساب min/max قبل أي حاجة
        close_prices = self.data['Close'].values
        self.price_min = close_prices.min()
        self.price_max = close_prices.max()
        self.price_range = self.price_max - self.price_min + 1e-8

        # دلوقتي نعمل reset
        self.reset()

    def reset(self):
        self.t = 0
        self.profits = 0.0
        self.positions = []
        self.position_value = 0.0
        self.history = [0.0] * self.history_length
        return self._get_observation()

    def _get_observation(self):
        current_price = self.data.iloc[self.t]['Close']
        norm_price = (current_price - self.price_min) / self.price_range
        norm_value = self.position_value / 100.0
        return [norm_value] + [norm_price] * self.history_length

    def __call__(self, action):
        reward = 0.0
        raw_profit = 0.0
        current_price = self.data.iloc[self.t]['Close']

        if action == 1:  # Buy
            self.positions.append(current_price)

        elif action == 2:  # Sell
            if len(self.positions) > 0:
                for buy_price in self.positions:
                    raw_profit += current_price - buy_price
                self.profits += raw_profit
                reward = raw_profit
                self.positions = []
            else:
                reward = -2.0  # عقوبة

        # تحديث position value
        self.position_value = sum(current_price - p for p in self.positions)

        # تحديث التاريخ
        self.t += 1
        self.history.pop(0)
        self.history.append(current_price)

        # Reward scaling
        reward = np.tanh(reward / 10.0)

        observation = self._get_observation()
        done = self.t >= len(self.data) - 1
        info = {'raw_profit': raw_profit, 'total_profits': self.profits}

        return observation, float(reward), info, done