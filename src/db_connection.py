"""Cấu hình kết nối đến SQL Server Data Warehouse."""

import os
from pathlib import Path

import pyodbc
from dotenv import load_dotenv

# Đọc file .env ở thư mục gốc dự án
env_path = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(env_path)


def get_connection():
    server = os.getenv("DB_SERVER")
    database = os.getenv("DB_NAME")
    driver = os.getenv("DB_DRIVER")

    if not all([server, database, driver]):
        raise ValueError("Thiếu cấu hình trong file .env")

    connection_string = (
        f"DRIVER={{{driver}}};"
        f"SERVER={server};"
        f"DATABASE={database};"
        "Trusted_Connection=yes;"
        "TrustServerCertificate=yes;"
    )

    return pyodbc.connect(connection_string)


# Chỉ chạy khi thực thi trực tiếp file này
if __name__ == "__main__":
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT @@SERVERNAME, DB_NAME()")
        print("Kết nối thành công:", cursor.fetchone())
