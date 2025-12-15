"""
Pytest 配置文件
提供共用的 fixtures 和設定
"""
import pytest
import sys
from pathlib import Path
from unittest.mock import MagicMock

# 將父目錄加入 Python 路徑
parent_dir = Path(__file__).parent.parent
sys.path.insert(0, str(parent_dir))

# Mock tools.tools 模組以避免導入錯誤
# 這是因為 tools 目錄下有 tools.py 文件，Python 會混淆包名和模組名
sys.modules['tools.tools'] = MagicMock()
sys.modules['tools'] = MagicMock()
