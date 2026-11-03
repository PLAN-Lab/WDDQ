import numpy as np


class ActionTokenizer:
    keys = [
        "forward",
        "back",
        "left",
        "right",
        "sprint",
        "sneak",
        "jump",
        "inventory",
        "ESC",
    ] + [f"hotbar.{i}" for i in range(1, 10)]

    def encode(self, action: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Returns keybd (18,), click (2,), and mouse action (2,) arrays"""
        keybd = np.zeros(len(self.keys), dtype=bool)
        for i, key in enumerate(self.keys):
            if action.get(key.replace("hotbar.", "selectHotbar."), 0):
                keybd[i] = 1
        click = np.array([action.get("attack", 0), action.get("use", 0)], dtype=bool)
        mouse = np.array(action.get("camera", [0.0, 0.0]), dtype=np.float32)
        return keybd, click, mouse

    def decode(self, keybd: np.ndarray, click: np.ndarray, mouse: np.ndarray) -> dict:
        action = {
            "ESC": 0,
            "attack": int(click[0]),
            "back": 0,
            "camera": [float(mouse[0]), float(mouse[1])],
            "drop": 0,
            "forward": 0,
            "hotbar.1": 0,
            "hotbar.2": 0,
            "hotbar.3": 0,
            "hotbar.4": 0,
            "hotbar.5": 0,
            "hotbar.6": 0,
            "hotbar.7": 0,
            "hotbar.8": 0,
            "hotbar.9": 0,
            "inventory": 0,
            "jump": 0,
            "left": 0,
            "pickItem": 0,
            "right": 0,
            "sneak": 0,
            "sprint": 0,
            "swapHands": 0,
            "use": int(click[1]),
        }
        for i, key in enumerate(self.keys):
            if keybd[i]:
                action[key] = 1
        return action
