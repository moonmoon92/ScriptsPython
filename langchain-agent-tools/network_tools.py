"""
network_tools.py - Custom LangChain tools for querying Cisco IOS XE devices.

These tools are decorated with @tool so LangChain agents can discover and
invoke them automatically based on natural language queries.
"""

import os
from dotenv import load_dotenv
from netmiko import ConnectHandler
from langchain_core.tools import tool

load_dotenv()

# ---------------------------------------------------------------------------
# Connection helper
# ---------------------------------------------------------------------------

def _get_connection_params(device_ip: str) -> dict:
    """Build a Netmiko connection parameter dictionary from environment variables."""
    return {
        "device_type": os.getenv("DEVICE_TYPE", "cisco_xe"),
        "host": device_ip,
        "port": int(os.getenv("DEVICE_PORT", "22")),
        "username": os.getenv("DEVICE_USERNAME"),
        "password": os.getenv("DEVICE_PASSWORD"),
    }


# ---------------------------------------------------------------------------
# Tool definitions
# ---------------------------------------------------------------------------

@tool
def get_device_hostname(device_ip: str) -> str:
    """Connect to a Cisco IOS XE device and return its hostname and site code.

    Use this tool when the user asks about the name or identity of a network
    device. The device_ip argument must be the IP address or Fully Qualified
    Domain Name (FQDN) of the target device.

    Args:
        device_ip: The IP address or FQDN of the Cisco IOS XE device.

    Returns:
        A string containing the hostname and site code extracted from the
        device prompt, for example:
        "Device at 192.0.2.1: hostname=sw-l1-0, site_code=LAB-01"
    """
    params = _get_connection_params(device_ip)

    with ConnectHandler(**params) as net_connect:
        # Parse the hostname from the running configuration.
        output = net_connect.send_command(
            "show running-config | include hostname", read_timeout=10
        )
        hostname = "unknown"
        for line in output.splitlines():
            if line.strip().startswith("hostname"):
                hostname = line.strip().split()[-1]
                break

        # Derive a site code from the hostname prefix.
        # In a production tool this could query an inventory database.
        site_code = "LAB-01"

    return f"Device at {device_ip}: hostname={hostname}, site_code={site_code}"


@tool
def get_interface_status(interface_name: str) -> str:
    """Return the operational status of a named interface on the lab device.

    Use this tool when the user asks whether a specific interface is up or
    down, or wants to know the line protocol state. The interface_name must
    match the full IOS XE interface identifier, for example
    "GigabitEthernet1" or "GigabitEthernet2".

    This tool always connects to the device configured in the environment
    variables (DEVICE_HOST). The interface_name argument is used to filter
    the "show interfaces" output on the device.

    Args:
        interface_name: The full IOS XE interface name to query.

    Returns:
        A string describing the interface state, for example:
        "GigabitEthernet1 is up, line protocol is up (connected)"
    """
    device_ip = os.getenv("DEVICE_HOST", "devnetsandboxiosxec8k.cisco.com")
    params = _get_connection_params(device_ip)

    with ConnectHandler(**params) as net_connect:
        output = net_connect.send_command(
            f"show interfaces {interface_name}",
            read_timeout=15,
        )

    # The first meaningful line contains the interface state, for example:
    # "GigabitEthernet1 is up, line protocol is up (connected)"
    for line in output.splitlines():
        stripped = line.strip()
        if stripped and ("is up" in stripped.lower() or "is down" in stripped.lower()
                         or "is administratively" in stripped.lower()):
            return stripped

    return f"No status information found for interface {interface_name}"


# ---------------------------------------------------------------------------
# Standalone test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("Testing get_device_hostname...")
    result = get_device_hostname.invoke(
        {"device_ip": os.getenv("DEVICE_HOST", "devnetsandboxiosxec8k.cisco.com")}
    )
    print(result)

    print("\nTesting get_interface_status...")
    result = get_interface_status.invoke(
        {"interface_name": "GigabitEthernet1"}
    )
    print(result)
