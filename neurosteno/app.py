"""Neurostenographer Windows desktop application."""
import json
import os
import queue
import sys
import threading
from datetime import datetime
from pathlib import Path
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, simpledialog
import soundfile as sf
import sounddevice as sd
from .engine import Engine, Cancelled
from .transcript import export, stamp

BASE=Path(sys.executable).parent if getattr(sys,'frozen',False) else Path(__file__).resolve().parents[1]
DATA=Path(os.environ.get('LOCALAPPDATA',str(Path.home())))/'Neurostenographer'
DATA.mkdir(parents=True,exist_ok=True)

class App:
    def __init__(self,root):
        self.root=root
        root.title('Нейростенографист · офлайн')
        root.geometry('1080x720')
        root.minsize(800,500)
        self.events=queue.Queue()
        self.cancel=threading.Event()
        self.engine=Engine(BASE/'models')
        self.rows=[]; self.names={}; self.busy=False; self.recording=None; self.audio=None
        self.record_file=None; self.audio_queue=None; self.record_writer=None; self.record_error=None
        self.session_path=None
        style=ttk.Style()
        style.theme_use('clam')
        style.configure('TButton',padding=9)
        style.configure('TLabel',font=('Segoe UI',10))
        frame=ttk.Frame(root,padding=20); frame.pack(fill='both',expand=True)
        ttk.Label(frame,text='Нейростенографист',font=('Segoe UI',24,'bold')).pack(anchor='w')
        ttk.Label(frame,text='Звук и текст остаются на этом компьютере. Интернет для работы не нужен.').pack(anchor='w',pady=(4,16))
        bar=ttk.Frame(frame); bar.pack(fill='x')
        self.open_btn=ttk.Button(bar,text='Открыть аудио',command=self.open_audio); self.open_btn.pack(side='left')
        self.rec_btn=ttk.Button(bar,text='● Записать',command=self.toggle_record); self.rec_btn.pack(side='left',padx=8)
        self.lang=tk.StringVar(value='Русский')
        self.lang_box=ttk.Combobox(bar,textvariable=self.lang,values=['Русский','Английский'],state='readonly',width=14)
        self.lang_box.pack(side='left')
        ttk.Button(bar,text='Открыть стенограмму',command=self.open_transcript).pack(side='right')
        self.status=tk.StringVar(value='Открой аудиофайл или начни запись.')
        ttk.Label(frame,textvariable=self.status,wraplength=980).pack(anchor='w',pady=12)
        self.progress=ttk.Progressbar(frame,mode='indeterminate');self.progress.pack(fill='x')
        search=ttk.Frame(frame);search.pack(fill='x',pady=10)
        ttk.Label(search,text='Поиск:').pack(side='left')
        self.query=tk.StringVar();self.query.trace_add('write',lambda *_:self.render())
        ttk.Entry(search,textvariable=self.query,width=40).pack(side='left',padx=8)
        ttk.Button(search,text='Переименовать голос',command=self.rename).pack(side='left')
        ttk.Button(search,text='▶ Прослушать',command=self.play).pack(side='left',padx=8)
        columns=('start','speaker','text')
        self.tree=ttk.Treeview(frame,columns=columns,show='headings',selectmode='browse')
        self.tree.heading('start',text='Время');self.tree.heading('speaker',text='Говорящий');self.tree.heading('text',text='Текст')
        self.tree.column('start',width=110,stretch=False);self.tree.column('speaker',width=140,stretch=False);self.tree.column('text',width=650)
        self.tree.pack(fill='both',expand=True)
        self.tree.bind('<Double-1>',lambda _:self.edit())
        self.tree.bind('<<TreeviewSelect>>',lambda _:self.show_detail())
        self.detail=tk.Text(frame,height=4,wrap='word',font=('Segoe UI',11))
        self.detail.pack(fill='x',pady=(6,0))
        self.detail.configure(state='disabled')
        bottom=ttk.Frame(frame);bottom.pack(fill='x',pady=(12,0))
        for ext in ('TXT','SRT','JSON'):
            ttk.Button(bottom,text=f'Сохранить {ext}',command=lambda e=ext:self.save(e)).pack(side='left',padx=(0,8))
        ttk.Button(bottom,text='Отменить обработку',command=self.cancel_work).pack(side='right')
        ttk.Label(frame,text='Двойной щелчок — исправить текст. Одновременная речь может остаться с меткой unknown.').pack(anchor='w',pady=(8,0))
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
        p=filedialog.askopenfilename(filetypes=[('Аудио','*.wav *.flac *.ogg *.mp3'),('Все файлы','*.*')])
        if p:self.process(p)
    def process(self,p):
        self.pending_audio=str(p);self.cancel.clear();self.set_busy(True)
        language=self.lang.get()
        def work():
            try:self.events.put(('done',self.engine.process(p,language,lambda m:self.events.put(('status',m)),self.cancel)))
            except Cancelled:self.events.put(('cancelled',None))
            except Exception as e:self.events.put(('error',str(e)))
        threading.Thread(target=work,daemon=True).start()
    def poll(self):
        try:
            while True:
                kind,value=self.events.get_nowait()
                if kind=='status':self.status.set(value)
                elif kind=='done':
                    self.audio=self.pending_audio;self.rows=value;self.names={};self.session_path=DATA/(datetime.now().strftime('%Y%m%d-%H%M%S')+'.json')
                    self.autosave();self.render();self.set_busy(False)
                elif kind=='cancelled':self.status.set('Обработка отменена.');self.set_busy(False)
                elif kind=='error':
                    self.status.set('Ошибка.');self.set_busy(False);messagebox.showerror('Не удалось обработать',value)
        except queue.Empty:pass
        if self.recording and self.record_error:
            messagebox.showerror('Ошибка записи',self.record_error);self.toggle_record(discard=True)
        self.root.after(100,self.poll)
    def toggle_record(self,discard=False):
        if self.busy:return
        if self.recording:
            stream=self.recording;self.recording=None
            stream.stop();stream.close()
            self.audio_queue.put(None);self.record_writer.join()
            self.rec_btn.configure(text='● Записать')
            self.open_btn.configure(state='normal')
            if not discard and not self.record_error:self.process(self.record_file)
            return
        p=DATA/(datetime.now().strftime('recording-%Y%m%d-%H%M%S')+'.wav')
        self.audio_queue=queue.Queue(maxsize=512);self.record_error=None
        def writer():
            try:
                with sf.SoundFile(p,'w',samplerate=16000,channels=1,subtype='PCM_16') as f:
                    while True:
                        chunk=self.audio_queue.get()
                        if chunk is None:break
                        f.write(chunk)
            except Exception as e:self.record_error=str(e)
        def callback(indata,frames,timing,status):
            if status:self.record_error='Потеря аудиоданных: '+str(status)
            try:self.audio_queue.put_nowait(indata.copy())
            except queue.Full:self.record_error='Диск не успевает сохранять запись.'
        try:
            stream=sd.InputStream(samplerate=16000,channels=1,dtype='float32',callback=callback)
            self.record_file=p;self.record_writer=threading.Thread(target=writer,daemon=True);self.record_writer.start()
            self.recording=stream;stream.start()
            self.rec_btn.configure(text='■ Стоп и расшифровать');self.open_btn.configure(state='disabled')
            self.status.set('Идёт запись микрофона. Нажми «Стоп и расшифровать».')
        except Exception as e:
            self.recording=None
            if self.record_writer and self.record_writer.is_alive():self.audio_queue.put(None)
            messagebox.showerror('Микрофон недоступен',str(e))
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
        r=self.selected()
        if not r:return
        name=simpledialog.askstring('Имя говорящего','Как подписать этот голос?',initialvalue=self.names.get(r['speaker_id'],r['speaker_id']))
        if name:self.names[r['speaker_id']]=name;self.autosave();self.render()
    def edit(self):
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
        try:
            with sf.SoundFile(self.audio) as f:
                f.seek(min(round(r['start_ms']*f.samplerate/1000),len(f)))
                audio=f.read(round((r['end_ms']-r['start_ms'])*f.samplerate/1000),dtype='float32')
                sd.play(audio,f.samplerate)
        except Exception as e:messagebox.showerror('Воспроизведение',str(e))
    def cancel_work(self):
        self.cancel.set()
        if self.busy:self.status.set('Отмена после текущего этапа…')
    def close(self):
        if self.recording:self.toggle_record(discard=True)
        self.cancel.set();sd.stop();self.root.destroy()

def main():
    root=tk.Tk()
    App(root)
    root.mainloop()

if __name__=='__main__':main()
