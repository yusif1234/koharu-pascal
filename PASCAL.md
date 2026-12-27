# Eksperimen Pascal SM 6.1 untuk Windows x64

**Status: belum terkompilasi dan belum diuji pada Koharu.** Branch ini memisahkan CUDA untuk model visual dari Vulkan untuk llama.cpp. Batas CUDA 13 bawaan tetap berlaku untuk paket resmi. Tanpa variabel lingkungan, aplikasi memakai perilaku asli. Paket CPU standar dapat tetap diunduh.

## Persiapan

Gunakan PowerShell 7.3+ dengan lingkungan x64 Developer Shell Visual Studio 2022 (MSVC yang kompatibel dengan CUDA 12.6), CUDA Toolkit 12.6 lengkap, Git, Python 3.12 x64, CMake 3.27+, dan Ninja. Periksa juga [prasyarat build Koharu](https://koharu.rs/development/setup) untuk Rust, LLVM, Bun, NASM dan Cargo Tauri. Sediakan ruang besar untuk PyTorch dan submodul. Gunakan folder pendek, kosong dan terpisah dari instalasi asli. Build lokal tidak memublikasikan artefak.

```powershell
git clone -b experimental/pascal-sm61 --single-branch https://github.com/yusif1234/koharu-torch-pascal.git
git clone -b experimental/pascal-sm61 --single-branch https://github.com/yusif1234/koharu-pascal.git
cd koharu-torch-pascal
./Build-Pascal.ps1 -CheckOnly
```

Lanjutkan hanya setelah semua prasyarat terpenuhi. Ganti F: dengan drive lokal yang cukup luas. Folder kerja belum boleh ada. Build dapat berlangsung berjam-jam. Skrip mengunduh sumber PyTorch v2.16.0 dan dependensi Python di venv. Periksa hasil setiap tahap sebelum lanjut.

```powershell
./Build-Pascal.ps1 -Work F:\kh61 -Jobs 2
```

Jangan buat sm61.ok sendiri. Hanya hasil uji konvolusi FP32 dan FFT yang berhasil boleh menghasilkan penanda itu. Kegagalan kompilasi kernel lama, dependensi DLL atau ketidakcocokan shim masih mungkin. Uji ini belum menguji semua operator model. Gunakan hanya DLL dari build sendiri.

## Aplikasi

```powershell
cd ../koharu-pascal
bun install
cargo check -p koharu-runtime -p koharu-ml
bun run build
```

Untuk pengujian gunakan akun Windows uji atau cadangan konfigurasi dan proyek. Tutup aplikasi asli. Hindari menyalin file ke folder instalasi. Jalankan dari folder hasil build sesuai petunjuk upstream, dengan variabel yang hanya berlaku pada sesi ini.

```powershell
$env:KOHARU_SM61_DIR='F:\kh61\runtime'
$env:RUST_LOG='info'
./target/release/koharu.exe
```

Periksa log untuk "SM61 Torch loaded". Status Vulkan di UI masih wajar. Uji satu halaman tanpa penerjemah dulu. Uji Detection, Hayai OCR, lalu LaMa secara terpisah pada gambar yang tulisannya melintasi ilustrasi. Pantau VRAM dengan `nvidia-smi -l 1`. Bandingkan waktu setelah pemanasan dan hasil dengan halaman yang sama pada mode standar. FP32 dan penggunaan bersama Vulkan dapat menghabiskan VRAM 4 GB. Pengujian model dan stabilitas saat keluar diperlukan sebelum penggunaan rutin.

## Kembali ke mode standar

Tutup proses, jalankan `Remove-Item Env:KOHARU_SM61_DIR -ErrorAction SilentlyContinue`, lalu mulai lagi. Jika DLL gagal dimuat, hentikan proses dahulu. Jangan mengganti DLL bawaan. Paket khusus tidak dimuat otomatis oleh Koharu resmi.
