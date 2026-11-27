"""Entry point for desktop and packaged offline acceptance."""
import sys
if __name__ == '__main__':
    if len(sys.argv)>1 and sys.argv[1]=='--self-test':
        import json,socket,threading
        from pathlib import Path
        from neurosteno.engine import Engine
        from neurosteno.transcript import export
        def forbidden(*a,**kw):raise RuntimeError('NETWORK FORBIDDEN')
        socket.socket.connect=forbidden
        socket.create_connection=forbidden
        base=Path(sys.executable).parent if getattr(sys,'frozen',False) else Path(__file__).resolve().parent
        output=Path(sys.argv[3])
        try:
            language=sys.argv[4] if len(sys.argv)>4 else 'Русский'
            mode=sys.argv[5] if len(sys.argv)>5 else 'whole'
            rows=Engine(base/'models').process(sys.argv[2],language,lambda m:None,threading.Event(),mode=mode)
            export(rows,output)
        except Exception:
            import traceback
            output.with_suffix('.error.txt').write_text(traceback.format_exc(),encoding='utf-8')
            raise
    else:
        from neurosteno.app import main
        main()

