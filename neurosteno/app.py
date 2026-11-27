"""Neurostenographer Windows desktop application."""
import json
import os
import queue
import sys
import threading
import tempfile
from datetime import datetime
from pathlib import Path
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, simpledialog
import soundfile as sf
import sounddevice as sd
from .engine import Engine, Cancelled
from .recording import Recorder, list_devices
from .media import excerpt
from .transcript import export, stamp

BASE=Path(sys.executable).parent if getattr(sys,'frozen',False) else Path(__file__).resolve().parents[1]
DATA=Path(os.environ.get('LOCALAPPDATA',str(Path.home())))/'Neurostenographer'
DATA.mkdir(parents=True,exist_ok=True)

class App:
    def __init__(self,root):
        self.root=root
        root.title('Нейростенографист · офлайн')
        root.geometry('1080x720')
        root.minsize(800,700)
        self.events=queue.Queue()
        self.cancel=threading.Event()
        self.engine=Engine(BASE/'models')
        self.rows=[]; self.names={}; self.busy=False; self.recording=None; self.audio=None
        self.record_file=None
        self.device_options={}
        self.play_cancel=threading.Event()
        self.session_path=None
        style=ttk.Style()
        style.theme_use('clam')
        style.configure('TButton',padding=9)
        style.configure('TLabel',font=('Segoe UI',10))
        frame=ttk.Frame(root,padding=20); frame.pack(fill='both',expand=True)
        ttk.Label(frame,text='Нейростенографист',font=('Segoe UI',24,'bold')).pack(anchor='w')
        ttk.Label(frame,text='Звук и текст остаются на этом компьютере. Интернет для работы не нужен.').pack(anchor='w',pady=(4,16))
        bar=ttk.Frame(frame); bar.pack(fill='x')
        self.open_btn=ttk.Button(bar,text='Открыть аудио / видео',command=self.open_audio); self.open_btn.pack(side='left')
        self.rec_btn=ttk.Button(bar,text='● Записать',command=self.toggle_record); self.rec_btn.pack(side='left',padx=8)
        self.lang=tk.StringVar(value='Русский')
        self.lang_box=ttk.Combobox(bar,textvariable=self.lang,values=['Русский','Английский'],state='readonly',width=14)
        self.lang_box.pack(side='left')
        ttk.Button(bar,text='Открыть стенограмму',command=self.open_transcript).pack(side='right')
        sources=ttk.LabelFrame(frame,text='Источники записи',padding=8)
        sources.pack(fill='x',pady=(12,0))
        self.source_vars={kind:tk.BooleanVar(value=(kind=='mic')) for kind in ('mic','system')}
        self.source_boxes={}
        for row,(kind,label) in enumerate((('mic','Микрофон'),('system','Звук компьютера'))):
            ttk.Checkbutton(sources,text=label,variable=self.source_vars[kind],
                            command=lambda k=kind:self.source_changed(k)).grid(row=row,column=0,sticky='w',padx=(0,12))
            box=ttk.Combobox(sources,state='readonly',width=65)
            box.grid(row=row,column=1,sticky='ew',pady=3)
            self.source_boxes[kind]=box
        sources.columnconfigure(1,weight=1)
        self.refresh_btn=ttk.Button(sources,text='Обновить',command=self.refresh_sources)
        self.refresh_btn.grid(row=0,column=2,rowspan=2,padx=(10,0))
        self.refresh_sources()
        self.status=tk.StringVar(value='Открой аудио или видео (MOV, AVI, MP4) либо начни запись.')
        ttk.Label(frame,textvariable=self.status,wraplength=980).pack(anchor='w',pady=12)
        self.progress=ttk.Progressbar(frame,mode='indeterminate');self.progress.pack(fill='x')
        search=ttk.Frame(frame);search.pack(fill='x',pady=10)
        ttk.Label(search,text='Поиск:').pack(side='left')
        self.query=tk.StringVar();self.query.trace_add('write',lambda *_:self.render())
        ttk.Entry(search,textvariable=self.query,width=40).pack(side='left',padx=8)
        ttk.Button(search,text='Переименовать голос',command=self.rename).pack(side='left')
        ttk.Button(search,text='▶ Прослушать',command=self.play).pack(side='left',padx=8)
        columns=('start','speaker','text')
        self.tree=ttk.Treeview(frame,columns=columns,show='headings',selectmode='browse',height=5)
        self.tree.heading('start',text='Время');self.tree.heading('speaker',text='Говорящий');self.tree.heading('text',text='Текст')
        self.tree.column('start',width=110,stretch=False);self.tree.column('speaker',width=140,stretch=False);self.tree.column('text',width=650)
        self.tree.pack(fill='both',expand=True)
        self.tree.bind('<Double-1>',lambda _:self.edit())
        self.tree.bind('<<TreeviewSelect>>',lambda _:self.show_detail())
        self.detail=tk.Text(frame,height=3,wrap='word',font=('Segoe UI',11))
        self.detail.pack(fill='x',pady=(6,0))
        self.detail.configure(state='disabled')
        bottom=ttk.Frame(frame);bottom.pack(fill='x',pady=(12,0))
        for ext in ('TXT','SRT','JSON'):
            ttk.Button(bottom,text=f'Сохранить {ext}',command=lambda e=ext:self.save(e)).pack(side='left',padx=(0,8))
        ttk.Button(bottom,text='Отменить обработку',command=self.cancel_work).pack(side='right')
        ttk.Label(frame,text='Большие файлы читаются частями. Номера говорящих относятся к своей части записи.').pack(anchor='w',pady=(8,0))
        root.protocol('WM_DELETE_WINDOW',self.close)
        root.after(100,self.poll)
    def set_busy(self,value):
        self.busy=value
        self.open_btn.configure(state='disabled' if value else 'normal')
        self.rec_btn.configure(state='disabled' if value else 'normal')
        self.lang_box.configure(state='disabled' if value else 'readonly')
        if value:self.progress.start(20)
        else:self.progress.stop()
    def open_audio(self):
        if self.busy or self.recording:return
        p=filedialog.askopenfilename(filetypes=[('Аудио и видео','*.mov *.avi *.mp4 *.mkv *.webm *.wav *.flac *.ogg *.mp3 *.m4a *.aac'),('Видео','*.mov *.avi *.mp4 *.mkv *.webm'),('Аудио','*.wav *.flac *.ogg *.mp3 *.m4a *.aac'),('Все файлы','*.*')])
        if not p:return
        output=filedialog.asksaveasfilename(title='Куда сохранить готовую расшифровку?',
                initialdir=Path(p).parent,initialfile=Path(p).stem+'.txt',defaultextension='.txt',
                filetypes=[('Текст TXT','*.txt'),('Субтитры SRT','*.srt'),('Стенограмма JSON','*.json')])
        if not output:return
        try:
            if Path(output).suffix.lower() not in ('.txt','.srt','.json'):
                raise ValueError('Выбери формат TXT, SRT или JSON.')
            if Path(output).resolve()==Path(p).resolve():
                raise ValueError('Файл результата должен отличаться от исходного файла.')
            with tempfile.TemporaryFile(dir=Path(output).parent):pass
        except Exception as exc:
            messagebox.showerror('Не удалось выбрать файл результата',str(exc));return
        self.process(p,output)
    def process(self,p,output=None):
        self.play_cancel.set();sd.stop()
        self.pending_audio=str(p);self.cancel.clear();self.set_busy(True)
        key=datetime.now().strftime('%Y%m%d-%H%M%S-%f')
        self.pending_session_path=DATA/(key+'.json')
        partial_json=DATA/(key+'.partial.json')
        target=Path(output) if output else None
        partial_output=target.with_name(target.stem+'.partial-'+key+target.suffix) if target else None
        language=self.lang.get()
        def checkpoint(rows,seconds,total):
            export(rows,partial_json,metadata={'audio':str(p),'processing_complete':False,'processed_seconds':seconds})
            if partial_output:export(rows,partial_output)
            self.events.put(('partial',(list(rows),partial_json)))
        def work():
            try:
                rows=self.engine.process(p,language,lambda m:self.events.put(('status',m)),self.cancel,on_chunk=checkpoint)
                if self.cancel.is_set():raise Cancelled()
                export(rows,self.pending_session_path,metadata={'audio':str(p),'processing_complete':True})
                if target:export(rows,target,metadata={'audio':str(p),'processing_complete':True})
                for temporary in (partial_json,partial_output):
                    if temporary:
                        try:temporary.unlink(missing_ok=True)
                        except OSError:pass
                self.events.put(('done',(rows,str(target) if target else None)))
            except Cancelled:
                saved=partial_output if partial_output and partial_output.exists() else partial_json
                self.events.put(('cancelled',str(saved) if partial_json.exists() else None))
            except Exception as e:
                detail=str(e)
                saved=partial_output if partial_output and partial_output.exists() else partial_json
                if partial_json.exists():detail+='\nПромежуточная расшифровка: '+str(saved)
                self.events.put(('error',detail))
        threading.Thread(target=work,daemon=True).start()
    def poll(self):
        try:
            while True:
                kind,value=self.events.get_nowait()
                if kind=='status':self.status.set(value)
                elif kind=='partial':
                    self.rows,self.session_path=value;self.names={};self.audio=self.pending_audio;self.render()
                elif kind=='done':
                    rows,output=value
                    self.audio=self.pending_audio;self.rows=rows;self.names={};self.session_path=self.pending_session_path
                    self.render();self.set_busy(False)
                    self.status.set(('Готово. Сохранено: '+output) if output else ('Готово. Стенограмма сохранена: '+str(self.session_path)))
                elif kind=='cancelled':
                    self.status.set('Обработка отменена.'+(' Промежуточный результат: '+value if value else ''));self.set_busy(False)
                elif kind=='error':
                    self.status.set('Ошибка.');self.set_busy(False);messagebox.showerror('Не удалось обработать',value)
                elif kind=='play_audio':
                    cancel,audio=value
                    if cancel is self.play_cancel and not cancel.is_set():sd.play(audio,16000)
                elif kind=='play_error':messagebox.showerror('Воспроизведение',value)
        except queue.Empty:pass
        if self.recording and self.recording.error:
            error=self.recording.error
            self.toggle_record(discard=True)
            messagebox.showerror('Ошибка записи',error)
        self.root.after(100,self.poll)
    def refresh_sources(self):
        if self.recording:return
        try:
            devices=list_devices()
            self.device_error=None
        except Exception as exc:
            devices=[];self.device_error=str(exc)
        for kind,box in self.source_boxes.items():
            previous=box.get()
            options={f'{d.name} [{d.index}]':d for d in devices if d.kind==kind}
            self.device_options[kind]=options
            box.configure(values=list(options))
            default=next((name for name,d in options.items() if d.default),next(iter(options),''))
            box.set(previous if previous in options else default)
    def source_changed(self,kind):
        if self.recording:
            try:self.recording.set_enabled(kind,self.source_vars[kind].get())
            except Exception as exc:
                self.source_vars[kind].set(False)
                messagebox.showerror('Источник недоступен',str(exc))
            self.record_status()
    def record_status(self):
        active=[label for kind,label in (('mic','микрофон'),('system','звук компьютера')) if self.source_vars[kind].get()]
        self.status.set('Идёт запись: '+(' + '.join(active) if active else 'оба источника выключены, записывается тишина')+'. Нажми «Стоп и расшифровать».')
    def recording_controls(self,active):
        for box in self.source_boxes.values():box.configure(state='disabled' if active else 'readonly')
        self.refresh_btn.configure(state='disabled' if active else 'normal')
        self.lang_box.configure(state='disabled' if active else 'readonly')
        self.open_btn.configure(state='disabled' if active else 'normal')
        self.rec_btn.configure(text='■ Стоп и расшифровать' if active else '● Записать')
    def toggle_record(self,discard=False):
        if self.busy:return
        if self.recording:
            recorder=self.recording;self.recording=None
            recorder.stop()
            self.recording_controls(False)
            if recorder.error:
                self.status.set('Запись остановлена с ошибкой. Файл сохранён: '+str(self.record_file))
                if not discard:messagebox.showerror('Ошибка записи',recorder.error)
            elif not discard:self.process(self.record_file)
            return
        try:
            self.play_cancel.set();sd.stop()
            devices={kind:self.device_options[kind].get(box.get()) for kind,box in self.source_boxes.items()}
            enabled={kind:var.get() for kind,var in self.source_vars.items()}
            if self.device_error:raise ValueError(self.device_error)
            p=DATA/(datetime.now().strftime('recording-%Y%m%d-%H%M%S-%f')+'.wav')
            recorder=Recorder(p,devices)
            recorder.start(enabled)
            self.record_file=p;self.recording=recorder
            self.recording_controls(True)
            self.record_status()
        except Exception as exc:
            messagebox.showerror('Не удалось начать запись',str(exc))
    def render(self):
        self.tree.delete(*self.tree.get_children())
        q=self.query.get().casefold()
        for i,r in enumerate(self.rows):
            speaker=self.names.get(r['speaker_id'],r['speaker_id'])
            if not q or q in (speaker+' '+r['text']).casefold():
                self.tree.insert('', 'end',iid=str(i),values=(stamp(r['start_ms']),speaker,r['text']))
    def show_detail(self):
        r=self.selected()
        self.detail.configure(state='normal')
        self.detail.delete('1.0','end')
        if r:self.detail.insert('1.0',r['text'])
        self.detail.configure(state='disabled')
    def selected(self):
        s=self.tree.selection()
        return self.rows[int(s[0])] if s else None
    def rename(self):
        if self.busy:return
        r=self.selected()
        if not r:return
        name=simpledialog.askstring('Имя говорящего','Как подписать этот голос?',initialvalue=self.names.get(r['speaker_id'],r['speaker_id']))
        if name:self.names[r['speaker_id']]=name;self.autosave();self.render()
    def edit(self):
        if self.busy:return
        r=self.selected()
        if not r:return
        text=simpledialog.askstring('Исправить текст','Текст реплики:',initialvalue=r['text'])
        if text is not None:r['text']=text;self.autosave();self.render()
    def autosave(self):
        if self.session_path:
            stage=self.session_path.with_suffix('.tmp')
            stage.write_text(json.dumps({'transcript':self.rows,'speaker_names':self.names,'audio':self.audio},ensure_ascii=False,indent=2),encoding='utf-8')
            stage.replace(self.session_path)
    def open_transcript(self):
        if self.busy or self.recording:return
        p=filedialog.askopenfilename(initialdir=DATA,filetypes=[('Стенограммы','*.json')])
        if not p:return
        try:
            data=json.loads(Path(p).read_text(encoding='utf-8-sig'))
            rows=data['transcript']
            for r in rows:
                assert isinstance(r['text'],str) and isinstance(r['speaker_id'],str)
                assert 0<=r['start_ms']<=r['end_ms']
            self.rows=rows;self.names=data.get('speaker_names',{});self.audio=data.get('audio');self.session_path=Path(p);self.render()
        except Exception as e:messagebox.showerror('Некорректная стенограмма',str(e))
    def save(self,extension):
        if not self.rows:return
        p=filedialog.asksaveasfilename(defaultextension='.'+extension.lower(),filetypes=[(extension,'*.'+extension.lower())])
        if p:export(self.rows,p,self.names);self.status.set('Сохранено: '+p)
    def play(self):
        r=self.selected()
        if not r or not self.audio or self.busy or self.recording:return
        self.play_cancel.set();sd.stop();self.play_cancel=threading.Event()
        cancel=self.play_cancel;path=self.audio
        def work():
            try:
                audio=excerpt(path,r['start_ms']/1000,(r['end_ms']-r['start_ms'])/1000,cancel)
                if not cancel.is_set():self.events.put(('play_audio',(cancel,audio)))
            except Cancelled:pass
            except Exception as exc:
                if not cancel.is_set():self.events.put(('play_error',str(exc)))
        threading.Thread(target=work,daemon=True).start()
    def cancel_work(self):
        self.cancel.set()
        if self.busy:self.status.set('Отмена после текущего этапа…')
    def close(self):
        if self.recording:self.toggle_record(discard=True)
        self.cancel.set();self.play_cancel.set();sd.stop();self.root.destroy()

def main():
    root=tk.Tk()
    App(root)
    root.mainloop()

if __name__=='__main__':main()
