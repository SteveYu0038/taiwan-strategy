"""《蕃薯的博弈》驗證用參考模型。

只用來檢驗世界模型與產生「標準對局」，不是遊戲本體。
"""

from .compile import Model, compile_pack
from .engine import Config, Engine, Result, State, explain
from .pack import Pack, PackError, load_pack, pack_from_dict, save_pack, validate

__all__ = ["Model", "compile_pack", "Config", "Engine", "Result", "State", "explain",
           "Pack", "PackError", "load_pack", "pack_from_dict", "save_pack", "validate"]
