#!/usr/bin/env python3
import glob
import os
import subprocess
import yaml

hsaco_notes = []
cu_objects = glob.glob(
    "/home/vik985/Documenti/llama.cpp-ornith-mi50/build-rocm/ggml/src/ggml-hip/CMakeFiles/ggml-hip.dir/__/ggml-cuda/*.cu.o"
)

fatbin = "/tmp/cur.fatbin"
hsaco = "/tmp/cur.hsaco"

for cu_o in sorted(cu_objects):
    try:
        r1 = subprocess.run(
            ["objcopy", "--dump-section", f".hip_fatbin={fatbin}", cu_o],
            capture_output=True,
        )
        if r1.returncode != 0:
            continue
        r2 = subprocess.run(
            [
                "/opt/rocm-6.2.0/lib/llvm/bin/clang-offload-bundler",
                "-type=o",
                "-targets=hipv4-amdgcn-amd-amdhsa--gfx906",
                f"-input={fatbin}",
                f"-output={hsaco}",
                "-unbundle",
            ],
            capture_output=True,
        )
        if r2.returncode != 0:
            continue
        r3 = subprocess.run(
            ["/opt/rocm-6.2.0/lib/llvm/bin/llvm-readelf", "--notes", hsaco],
            capture_output=True,
            text=True,
        )
        lines = r3.stdout.splitlines()
        yaml_lines = []
        capture = False
        for line in lines:
            if "amdhsa.kernels:" in line:
                capture = True
            if capture:
                yaml_lines.append(line)
        if yaml_lines:
            data = yaml.safe_load("\n".join(yaml_lines))
            kernels = data.get("amdhsa.kernels", [])
            for k in kernels:
                hsaco_notes.append({
                    "src": os.path.basename(cu_o),
                    "name": k.get(".name"),
                    "vgpr": k.get(".vgpr_count", 0),
                    "sgpr": k.get(".sgpr_count", 0),
                    "spill_vgpr": k.get(".vgpr_spill_count", 0),
                    "scratch": k.get(".private_segment_fixed_size", 0),
                    "lds": k.get(".group_segment_fixed_size", 0),
                })
    except Exception as e:
        print(f"Error processing {cu_o}: {e}")

print(f"Total kernels extracted: {len(hsaco_notes)}")
spilling = [k for k in hsaco_notes if k.get("scratch", 0) > 0 or k.get("spill_vgpr", 0) > 0]
print(f"Kernels with spill/scratch: {len(spilling)}")
for k in spilling[:20]:
    print(f"  {k['src']} | {k['name']}: Scratch={k['scratch']} SpillVGPR={k['spill_vgpr']} VGPR={k['vgpr']}")

out_audit = "/home/vik985/Documenti/llama.cpp-ornith-mi50/benchmarks/fase0_profile/vgpr_audit.txt"
with open(out_audit, "w") as f:
    for k in sorted(hsaco_notes, key=lambda x: (x.get("scratch", 0), x.get("vgpr", 0)), reverse=True):
        f.write(
            f"{k['src']}: {k['name']} | VGPR={k['vgpr']} SGPR={k['sgpr']} "
            f"Scratch={k['scratch']} SpillVGPR={k['spill_vgpr']}\n"
        )
print(f"Wrote audit to {out_audit}")
