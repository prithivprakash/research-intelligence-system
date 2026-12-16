"""Print the first free local port from 8000 up (used by start.bat)."""

import socket

for port in range(8000, 8100):
    with socket.socket() as sock:
        try:
            sock.bind(("127.0.0.1", port))
        except OSError:
            continue
    print(port)
    break
