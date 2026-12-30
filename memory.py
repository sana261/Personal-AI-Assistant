
import sqlite3
from datetime import datetime


DB_NAME = "assistant_memory.db"


def get_connection():
    conn = sqlite3.connect(DB_NAME)
    conn.row_factory = sqlite3.Row
    return conn


# DATABASE SETUP
def initialize_memory():

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS chats (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS conversations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS long_term_memory (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            fact TEXT NOT NULL UNIQUE,
            created_at TEXT NOT NULL
        )
    """)

    columns = [
        row["name"]
        for row in cursor.execute(
            "PRAGMA table_info(conversations)"
        ).fetchall()
    ]

    if "chat_id" not in columns:
        cursor.execute(
            "ALTER TABLE conversations ADD COLUMN chat_id INTEGER"
        )

    cursor.execute(
        "SELECT id FROM chats LIMIT 1"
    )

    if cursor.fetchone() is None:

        cursor.execute("""
            INSERT INTO chats (title, created_at)
            VALUES (?, ?)
        """, ("Previous Chat", datetime.now().isoformat()))

    cursor.execute("SELECT id FROM chats ORDER BY id LIMIT 1")
    default_chat = cursor.fetchone()["id"]

    cursor.execute("""
        UPDATE conversations
        SET chat_id = ?
        WHERE chat_id IS NULL
    """, (default_chat,))

    conn.commit()
    conn.close()


# CREATE NEW CHAT
def create_chat(title="New Chat"):

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        INSERT INTO chats (title, created_at)
        VALUES (?, ?)
    """, (title, datetime.now().isoformat()))

    chat_id = cursor.lastrowid

    conn.commit()
    conn.close()

    return chat_id


# GET ALL CHATS
def get_chats():

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT * FROM chats
        ORDER BY id DESC
    """)

    chats = [dict(row) for row in cursor.fetchall()]

    conn.close()

    return chats


# UPDATE CHAT TITLE
def update_chat_title(chat_id, title):

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        UPDATE chats
        SET title = ?
        WHERE id = ?
    """, (title[:60], chat_id))

    conn.commit()
    conn.close()


# SAVE MESSAGE
def save_message(chat_id, role, content):

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        INSERT INTO conversations
        (chat_id, role, content, created_at)
        VALUES (?, ?, ?, ?)
    """, (
        chat_id,
        role,
        content,
        datetime.now().isoformat()
    ))

    conn.commit()
    conn.close()


# LOAD MESSAGES FOR ONE CHAT
def load_messages(chat_id, limit=50):

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT role, content
        FROM conversations
        WHERE chat_id = ?
        ORDER BY id DESC
        LIMIT ?
    """, (chat_id, limit))

    rows = cursor.fetchall()

    conn.close()

    rows.reverse()

    return [
        {
            "role": row["role"],
            "content": row["content"]
        }
        for row in rows
    ]


# DELETE ONE CHAT
def delete_chat(chat_id):

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        "DELETE FROM conversations WHERE chat_id = ?",
        (chat_id,)
    )

    cursor.execute(
        "DELETE FROM chats WHERE id = ?",
        (chat_id,)
    )

    conn.commit()
    conn.close()


# SAVE LONG-TERM FACT
def save_fact(fact):

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        INSERT OR IGNORE INTO long_term_memory
        (fact, created_at)
        VALUES (?, ?)
    """, (fact, datetime.now().isoformat()))

    conn.commit()
    conn.close()


# GET LONG-TERM FACTS
def get_facts():

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT fact
        FROM long_term_memory
        ORDER BY id DESC
    """)

    rows = cursor.fetchall()

    conn.close()

    return [row["fact"] for row in rows]


# CLEAR ALL DATA
def clear_memory():

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("DELETE FROM conversations")
    cursor.execute("DELETE FROM chats")
    cursor.execute("DELETE FROM long_term_memory")

    conn.commit()
    conn.close()


initialize_memory()
