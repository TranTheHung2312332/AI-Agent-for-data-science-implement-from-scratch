# AI Agent for data science, implement from scratch

## Jupyter runtime core

Dùng Python 3.12. Cài `requirements.txt` vào venv của dự án và mở JupyterLab trên
loopback với xác thực token. Chạy từ thư mục gốc của repo.

```bash
python -m pip install -r requirements.txt
python -m jupyterlab --no-browser --ip=127.0.0.1 --port=8888
```

Ở terminal WSL thứ hai, kích hoạt cùng venv, nhập token mà server cấp rồi chạy
smoke. Có thể dùng `.env` theo `.env.example` để cấu hình địa chỉ và token.

```bash
read -rs DSA_JUPYTER_TOKEN
export DSA_JUPYTER_TOKEN
python -m src.main smoke
unset DSA_JUPYTER_TOKEN
```

Smoke kiểm tra kết nối có xác thực, tạo một kernel Python, chạy `print(1 + 1)` và
dọn đúng kernel đó. `python -m src.main` vẫn chạy smoke và có thể lấy token từ
Jupyter local cổng 8888 chạy dưới cùng tài khoản. Giới hạn output tối thiểu là
2 byte để biểu diễn danh sách JSON rỗng.

Jupyter local chạy code với quyền tài khoản hiện tại. Chỉ chạy code đáng tin cậy.
Một lần thực thi bị timeout hoặc mất kết nối sau dispatch có thể đã thay đổi trạng
thái kernel. Kernel phải được khởi động lại trước khi dùng tiếp.

## Kiểm thử

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -m 'not integration'
```

Để chạy `python -m pytest -m integration`, cấu hình `DSA_TEST_JUPYTER_URL`,
`DSA_TEST_JUPYTER_TOKEN` và `DSA_TEST_RUNTIME_ROOT` cho một Jupyter Server thử nghiệm
có kernel `python3` và thư mục gốc dành riêng. Bộ kiểm thử chỉ tạo và dọn các
kernel mà nó sở hữu.
