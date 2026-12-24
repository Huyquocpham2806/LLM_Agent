# Nhật ký sử dụng công cụ AI

Ghi nhận các lần sử dụng công cụ AI trong quá trình thực hiện đồ án để tổng hợp vào **Mục 8 của `BaoCao.pdf`** theo quy định liêm chính học thuật của môn học.

> **Lưu ý:** Chỉ dùng AI cho các việc được phép (giải thích khái niệm, hỗ trợ cấu hình khung repo, gợi ý sửa lỗi, review mã tự viết, gợi ý test case). Tuyệt đối không dùng AI sinh thiết kế Class Diagram hoặc phần lớn mã nguồn OOP.

| Ngày | Thành viên | Công cụ AI | Mục đích sử dụng | Phần / File liên quan |
| :--- | :--- | :--- | :--- | :--- |
| 2026-12-20 | Huy | Antigravity | Tư vấn phân chia thứ tự ưu tiên khởi tạo dự án và dựng khung boilerplate ban đầu (`pyproject.toml`, `.gitignore`, `README.md`, cấu trúc thư mục) | `pyproject.toml`, `.gitignore`, `README.md`, `docs/` |
| 2026-12-21 | Thiên | Antigravity | Giải thích vai trò trong WBS, khái niệm Exception và kế thừa từ lớp `Exception` trong Python; review code tự viết, hướng dẫn sửa lỗi định dạng Ruff, kiểm tra (`ruff`, `mypy`, `pytest`) và quy trình Git PR | `src/llm_agent/exceptions.py` |
| 2026-12-21 | Thiên | Antigravity | Giải thích `ABC`/`@abstractmethod` qua ví dụ `Shape`, cấp khung `# TODO` cho 2 lớp `BaseTool`/`CalculatorTool`,hỗ trợ khung # TODO & review cho LocalDataTool, LookupTool review lỗi `ruff`/`mypy --strict` và logic trên code tự viết | `src/llm_agent/tools.py` |
| 2026-12-25 | Thiên | Antigravity | Giải thích `ToolRegistry` và cách khớp `ReActStrategy`, cấp khung `# TODO` cho lớp `ToolRegistry`, review lỗi `ruff`/`mypy` và kiểm tra tích hợp trên code tự viết | `src/llm_agent/tools.py` |