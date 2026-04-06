import sys

def main():
    try:
        from bot import run_bot
        print("🚀 Telegram-bot initialization...")
        run_bot()
    except ImportError as e:
        print(f"✖ Import Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()