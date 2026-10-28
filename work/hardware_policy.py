"""One compatibility policy shared by setup, diagnostics and tests."""
def gpu_policy(major,minor=0):
    major,minor=int(major),int(minor)
    if major<5:raise ValueError('需要计算能力 >= 5.0 的 NVIDIA GPU')
    cap=major+minor/10
    return dict(torch='2.11.0',cuda_wheel='cu126' if cap<7.5 else 'cu128',
                amp_allowed=major>=7,fused_optimizer=major>=7,tf32=major>=8,
                capability=[major,minor],legacy=cap<7.5)

def supports_arch(capability,arches):
    major,minor=capability
    # Cubins are compatible with later minor versions of the same major.
    return any(a.startswith('sm_') and a[3:].isdigit() and int(a[3:])//10==major
               and int(a[3:])%10<=minor for a in arches)
