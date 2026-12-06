"""
配置管理器
统一加载、验证和管理系统配置
"""

import json
import yaml
from pathlib import Path
from typing import Dict, Any, Optional, Union
from utils.exceptions import ConfigurationError
from utils.logger import get_logger

logger = get_logger()


class ConfigManager:
    """配置管理器"""
    
    def __init__(self):
        self.configs: Dict[str, Any] = {}
        self.config_paths: Dict[str, Path] = {}
    
    def load_json(self, config_path: Union[str, Path], key: Optional[str] = None) -> Dict[str, Any]:
        """
        加载JSON配置文件
        
        Args:
            config_path: 配置文件路径
            key: 可选的配置键名（用于在ConfigManager中存储）
        
        Returns:
            配置字典
        """
        config_path = Path(config_path)
        if not config_path.exists():
            raise ConfigurationError(f"配置文件不存在: {config_path}")
        
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                config = json.load(f)
            
            if key:
                self.configs[key] = config
                self.config_paths[key] = config_path
            
            logger.info(f"已加载JSON配置: {config_path}")
            return config
        
        except json.JSONDecodeError as e:
            raise ConfigurationError(f"JSON配置文件格式错误: {config_path}, {e}")
        except Exception as e:
            raise ConfigurationError(f"加载配置文件失败: {config_path}, {e}")
    
    def load_yaml(self, config_path: Union[str, Path], key: Optional[str] = None) -> Dict[str, Any]:
        """
        加载YAML配置文件
        
        Args:
            config_path: 配置文件路径
            key: 可选的配置键名（用于在ConfigManager中存储）
        
        Returns:
            配置字典
        """
        config_path = Path(config_path)
        if not config_path.exists():
            raise ConfigurationError(f"配置文件不存在: {config_path}")
        
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                config = yaml.safe_load(f)
            
            if config is None:
                config = {}
            
            if key:
                self.configs[key] = config
                self.config_paths[key] = config_path
            
            logger.info(f"已加载YAML配置: {config_path}")
            return config
        
        except yaml.YAMLError as e:
            raise ConfigurationError(f"YAML配置文件格式错误: {config_path}, {e}")
        except Exception as e:
            raise ConfigurationError(f"加载配置文件失败: {config_path}, {e}")
    
    def get(self, key: str, default: Any = None) -> Any:
        """
        获取配置值
        
        Args:
            key: 配置键名（支持点号分隔的嵌套键，如 'avoidance.max_speed'）
            default: 默认值
        
        Returns:
            配置值
        """
        keys = key.split('.')
        value = self.configs
        
        for k in keys:
            if isinstance(value, dict):
                value = value.get(k)
                if value is None:
                    return default
            else:
                return default
        
        return value
    
    def set(self, key: str, value: Any):
        """
        设置配置值
        
        Args:
            key: 配置键名（支持点号分隔的嵌套键）
            value: 配置值
        """
        keys = key.split('.')
        config = self.configs
        
        # 确保嵌套字典存在
        for k in keys[:-1]:
            if k not in config:
                config[k] = {}
            config = config[k]
        
        config[keys[-1]] = value
        logger.debug(f"已设置配置: {key} = {value}")
    
    def get_config(self, key: str) -> Optional[Dict[str, Any]]:
        """
        获取已加载的配置
        
        Args:
            key: 配置键名
        
        Returns:
            配置字典，如果不存在返回None
        """
        return self.configs.get(key)


# 全局配置管理器实例
_config_manager: Optional[ConfigManager] = None


def get_config_manager() -> ConfigManager:
    """获取全局配置管理器实例"""
    global _config_manager
    if _config_manager is None:
        _config_manager = ConfigManager()
    return _config_manager
