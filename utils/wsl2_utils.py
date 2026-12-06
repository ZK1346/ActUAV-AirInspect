"""
WSL2 工具函数
用于检测 Windows 主机 IP 等 WSL2 特定功能
"""

import subprocess
import platform
from typing import Optional


def is_wsl2() -> bool:
    """
    检测是否在 WSL2 环境中运行
    
    Returns:
        True 如果在 WSL2 中，False 否则
    """
    try:
        if platform.system() != 'Linux':
            return False
        
        # 检查 /proc/version 中是否包含 microsoft 或 wsl
        with open('/proc/version', 'r') as f:
            version_info = f.read().lower()
            return 'microsoft' in version_info or 'wsl' in version_info
    except:
        return False


def get_windows_host_ip() -> Optional[str]:
    """
    获取 Windows 主机 IP（在 WSL2 中）
    
    Returns:
        Windows 主机 IP 地址，如果无法获取则返回 None
    """
    if not is_wsl2():
        return None
    
    # 方法1: 从 /etc/resolv.conf 获取（最可靠）
    try:
        with open('/etc/resolv.conf', 'r') as f:
            for line in f:
                if line.startswith('nameserver'):
                    ip = line.split()[1]
                    # 验证 IP 格式
                    if _is_valid_ip(ip):
                        return ip
    except:
        pass
    
    # 方法2: 从路由表获取
    try:
        result = subprocess.run(['ip', 'route', 'show'], 
                              capture_output=True, text=True, timeout=2)
        for line in result.stdout.split('\n'):
            if 'default' in line.lower():
                parts = line.split()
                if len(parts) >= 3:
                    ip = parts[2]
                    if _is_valid_ip(ip):
                        return ip
    except:
        pass
    
    return None


def _is_valid_ip(ip: str) -> bool:
    """
    简单验证 IP 地址格式
    
    Args:
        ip: IP 地址字符串
        
    Returns:
        True 如果是有效的 IP 地址格式
    """
    try:
        parts = ip.split('.')
        if len(parts) != 4:
            return False
        for part in parts:
            num = int(part)
            if num < 0 or num > 255:
                return False
        return True
    except:
        return False


def get_airsim_ip(default: str = "127.0.0.1") -> str:
    """
    获取 AirSim 连接 IP
    
    如果在 WSL2 中且 AirSim 在 Windows 上运行，返回 Windows 主机 IP
    否则返回默认 IP
    
    Args:
        default: 默认 IP 地址
        
    Returns:
        AirSim IP 地址
    """
    if is_wsl2():
        windows_ip = get_windows_host_ip()
        if windows_ip:
            print(f"  [WSL2] 检测到 Windows 主机 IP: {windows_ip}")
            print(f"  [WSL2] 如果 AirSim 在 Windows 上运行，将使用此 IP 连接")
            return windows_ip
        else:
            print(f"  [WSL2] 警告: 无法获取 Windows 主机 IP，使用默认 IP: {default}")
    else:
        print(f"  [本地] 非 WSL2 环境，使用默认 IP: {default}")
    
    return default

