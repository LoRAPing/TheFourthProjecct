import sys

from kant4.app.cli.dispatcher import run_cli_command

if __name__ == "__main__":
    raise SystemExit(run_cli_command(sys.argv[1:]))
