r"""
diagnose_cuda_dll.py — Script chẩn đoán lỗi load cublas64_12.dll trên Windows

Cách dùng: đặt file này vào D:\Projects\AI\voice-translator\ rồi chạy:
  python diagnose_cuda_dll.py
"""

import ctypes
import io
import os
import sys

if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

if sys.platform != "win32":
    print("Script này chỉ dùng cho Windows.")
    sys.exit(1)

print("=" * 70)
print("BƯỚC 1: Kiểm tra các thư mục chứa DLL từ pip package")
print("=" * 70)

packages_to_check = ["cublas", "cudnn", "cuda_runtime", "nvjitlink"]
found_dirs = []

for pkg_name in packages_to_check:
    try:
        module = __import__(f"nvidia.{pkg_name}", fromlist=[pkg_name])
        paths = list(module.__path__)
        if not paths:
            print(f"[X] nvidia.{pkg_name}: __path__ RỖNG (namespace package lỗi)")
            continue
        pkg_dir = paths[0]
        bin_dir = os.path.join(pkg_dir, "bin")
        exists = os.path.isdir(bin_dir)
        print(f"[{'OK' if exists else 'X '}] nvidia.{pkg_name} -> {bin_dir} (tồn tại: {exists})")
        if exists:
            files = os.listdir(bin_dir)
            dll_files = [f for f in files if f.lower().endswith(".dll")]
            print(f"       Có {len(dll_files)} file .dll: {dll_files}")
            found_dirs.append(bin_dir)
    except ModuleNotFoundError as e:
        print(f"[X] nvidia.{pkg_name}: CHƯA CÀI ({e})")
    except Exception as e:
        print(f"[X] nvidia.{pkg_name}: Lỗi khác - {e}")

print()
print("=" * 70)
print("BƯỚC 2: Tìm cụ thể file cublas64_12.dll và cudnn64_9.dll ở đâu")
print("=" * 70)

target_dlls = ["cublas64_12.dll", "cublasLt64_12.dll", "cudnn64_9.dll", "nvJitLink64_12.dll"]
for dll_name in target_dlls:
    locations = [d for d in found_dirs if os.path.isfile(os.path.join(d, dll_name))]
    if locations:
        print(f"[OK] {dll_name} tìm thấy tại: {locations[0]}")
    else:
        print(f"[X ] {dll_name} KHÔNG tìm thấy trong bất kỳ thư mục nào đã quét")

print()
print("=" * 70)
print("BƯỚC 3: Thêm thư mục vào DLL search path rồi thử load trực tiếp")
print("=" * 70)

for d in found_dirs:
    os.add_dll_directory(d)
    print(f"Đã add_dll_directory: {d}")

print()
for dll_name in ["cublas64_12.dll", "cudnn64_9.dll"]:
    try:
        ctypes.WinDLL(dll_name)
        print(f"[OK] Load thành công: {dll_name}")
    except OSError as e:
        print(f"[X ] Load THẤT BẠI: {dll_name}")
        print(f"       Chi tiết lỗi: {e}")

print()
print("=" * 70)
print("Gửi lại TOÀN BỘ output ở trên cho Claude để chẩn đoán chính xác.")
print("=" * 70)
