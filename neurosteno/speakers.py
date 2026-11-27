"""Inline speaker names; no selection or modal dialog is required."""
import tkinter as tk
from tkinter import ttk


class SpeakerPanel(ttk.LabelFrame):
    def __init__(self, parent, on_name, on_play):
        super().__init__(parent, text='Голоса — впиши имена, они применятся ко всей стенограмме', padding=4)
        self.on_name, self.on_play = on_name, on_play
        self.ids = ()
        self.variables = {}
        self.canvas = tk.Canvas(self, height=28, highlightthickness=0)
        self.canvas.pack(side='left', fill='x', expand=True)
        scrollbar = ttk.Scrollbar(self, orient='vertical', command=self.canvas.yview)
        scrollbar.pack(side='right', fill='y')
        self.canvas.configure(yscrollcommand=scrollbar.set)
        self.inner = ttk.Frame(self.canvas)
        self.window = self.canvas.create_window(0, 0, anchor='nw', window=self.inner)
        self.inner.bind('<Configure>', lambda _:self.canvas.configure(scrollregion=self.canvas.bbox('all')))
        self.canvas.bind('<Configure>', lambda e:self.canvas.itemconfigure(self.window, width=e.width))
        self.sync([], {})

    def sync(self, rows, names, force=False):
        ids = tuple(dict.fromkeys(r['speaker_id'] for r in rows if r['speaker_id'] != 'unknown'))
        if ids == self.ids and self.inner.winfo_children() and not force:
            return
        self.ids = ids
        for child in self.inner.winfo_children():child.destroy()
        self.variables = {}
        if not ids:
            ttk.Label(self.inner,text='После распознавания здесь появятся Голос 1, Голос 2…').grid(sticky='w')
        for i, sid in enumerate(ids):
            card = ttk.Frame(self.inner,padding=(3,2))
            card.grid(row=i//3,column=i%3,sticky='ew')
            self.inner.columnconfigure(i%3,weight=1)
            label = sid.replace('Говорящий', 'Голос')
            ttk.Label(card,text=label).pack(side='left',padx=(0,4))
            value = tk.StringVar(value=names.get(sid,''))
            self.variables[sid] = value
            ttk.Entry(card,textvariable=value,width=15).pack(side='left',fill='x',expand=True)
            ttk.Button(card,text='▶',width=2,command=lambda s=sid:self.on_play(s)).pack(side='left',padx=(3,0))
            value.trace_add('write',lambda *_,s=sid,v=value:self.on_name(s,v.get()))
        self.canvas.configure(height=min(3,max(1,(len(ids)+2)//3))*28)
