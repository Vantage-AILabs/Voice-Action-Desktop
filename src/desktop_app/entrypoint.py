"""Windowed entry point with persistent Qt startup and error logging."""
from __future__ import annotations
import faulthandler
import os
from pathlib import Path
import sys
import traceback


def main():
    folder = Path(os.environ.get('LOCALAPPDATA', Path.home()))/'VoiceActionAssistant'/'logs'
    folder.mkdir(parents=True, exist_ok=True)
    log = (folder/'desktop.log').open('a', encoding='utf-8', buffering=1)
    sys.stdout = sys.stderr = log
    faulthandler.enable(log)
    try:
        from datetime import datetime
        print('\nStarting desktop app:', datetime.now().isoformat())
        from PySide6.QtWidgets import QApplication, QMessageBox
        from .customer_window import CustomerWindow

        app = QApplication(sys.argv)
        app.setApplicationName('Voice Action')
        app.setStyle('Fusion')

        def report(kind, value, tb):
            traceback.print_exception(kind, value, tb, file=log)
            QMessageBox.critical(None, 'Voice Action', str(value)+'\n\nLog: '+str(folder/'desktop.log'))

        sys.excepthook = report
        window = CustomerWindow(folder.parent/'desktop-config.json')
        window.show()
        return app.exec()
    except Exception as exc:
        traceback.print_exc(file=log)
        if os.name == 'nt':
            import ctypes
            ctypes.windll.user32.MessageBoxW(None, str(exc)+'\n\nLog: '+str(folder/'desktop.log'),
                                             'Voice Action Assistant — startup failed', 0x10)
        return 1
    finally:
        log.flush()


if __name__ == '__main__':
    raise SystemExit(main())
