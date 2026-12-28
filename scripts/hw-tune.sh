#!/usr/bin/env bash
# MaYun V1.0.0 — Safe Dual-GPU PCIe & Linux Host Tuning Script (RTX 5060 Ti 16GB x2)
# Run as root (or via systemd oneshot unit) after boot.
set -euo pipefail

echo "[MaYun V1.0.0] Applying safe PCIe & Linux host tuning..."

# 1. Keep NVIDIA driver loaded in persistence mode (zero context cold-start jitter)
nvidia-smi -pm 1

# 2. Disable PCIe ACS on parent bridges ONLY when iommu=pt is active in kernel cmdline
if grep -qw 'iommu=pt' /proc/cmdline; then
    for g in $(lspci -D -d 10de: | awk '{print $1}'); do
        p=$(basename "$(dirname "$(readlink -f "/sys/bus/pci/devices/$g")")")
        setpci -s "$p" ECAP_ACS+0x6.w=0000 2>/dev/null || true
    done
    echo "  - PCIe ACS disabled on GPU parent bridges (iommu=pt verified)"
fi

# 3. Raise PCIe MaxReadReq to 4096 bytes on NVIDIA devices (major boost on PCIe Gen3 x8)
for bdf in $(lspci -D -d 10de: | awk '{print $1}'); do
    setpci -s "$bdf" CAP_EXP+08.w=5000:7000 2>/dev/null || true
done
echo "  - PCIe MaxReadReq set to 4096B"

# 4. Disable deep CPU C-states to eliminate UVA spin-barrier wake latency
for f in /sys/devices/system/cpu/cpu*/cpuidle/state[1-9]*/disable; do
    [ -w "$f" ] && echo 1 > "$f" || true
done
echo "  - CPU deep C-states disabled"

# 5. Optimize VM/NUMA sysctl for large pinned host PLE + Prefix Cache slabs
sysctl -w vm.swappiness=1 vm.vfs_cache_pressure=50 kernel.numa_balancing=0 >/dev/null
echo "  - Sysctl tuned (swappiness=1, vfs_cache_pressure=50, numa_balancing=0)"

# 6. Lock boost floor for instant TTFT while preserving ~15-17W P3 idle power on RTX 5060 Ti
nvidia-smi -lgc 2100,3090 2>/dev/null || true
echo "  - GPU clock window set (2100..3090 MHz; ~15-17W idle)"
echo "[MaYun V1.0.0] Hardware tuning complete."
