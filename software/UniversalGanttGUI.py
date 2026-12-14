import sys, json, copy
from pathlib import Path
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (QApplication,QMainWindow,QWidget,QVBoxLayout,QHBoxLayout,QFormLayout,QLineEdit,QSpinBox,QDoubleSpinBox,QCheckBox,QPushButton,QTabWidget,QTreeWidget,QTreeWidgetItem,QTableWidget,QTableWidgetItem,QHeaderView,QSplitter,QScrollArea,QLabel,QFileDialog,QMessageBox,QColorDialog,QInputDialog)
import matplotlib
matplotlib.use('QtAgg')
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
import matplotlib.pyplot as plt
from UniversalGantt import create_gantt, DEFAULTS, PALETTE

class Window(QMainWindow):
    def __init__(self):
        super().__init__(); self.setWindowTitle('UniversalGantt 2.0 | Interactive Designer'); self.resize(1500,900)
        self.loading=False; self.fig=None; self.canvas=None; self.toolbar=None; self.fields={}; self.styles={}
        self.timer=QTimer(self); self.timer.setSingleShot(True); self.timer.timeout.connect(self.refresh)
        root=QWidget(); self.setCentralWidget(root); layout=QVBoxLayout(root)
        bar=QHBoxLayout(); layout.addLayout(bar)
        for name,fn in [('New',self.new),('Open project',self.open),('Save project',self.save),('Export chart',self.export),('Refresh',self.refresh)]: self.button(bar,name,fn)
        bar.addStretch(); self.live=QCheckBox('Live preview'); self.live.setChecked(True); self.live.toggled.connect(self.changed); bar.addWidget(self.live)
        split=QSplitter(); layout.addWidget(split,1); tabs=QTabWidget(); split.addWidget(tabs)
        general=QWidget(); form=QFormLayout(general); tabs.addTab(general,'Project')
        for key,label,default in [('title','Title',''),('subtitle','Subtitle',''),('unit','Time unit','Month'),('total_periods','Duration',12),('output','Output name','Gantt_Timeline'),('period_labels','Custom labels (separate with |)','')]: self.field(form,self.fields,key,label,default)
        tasks=QWidget(); tl=QVBoxLayout(tasks); tabs.addTab(tasks,'Activities'); self.tree=QTreeWidget(); self.tree.setHeaderLabels(['Group / activity','Start','End','Colour / auto','Legend']); self.tree.header().setSectionResizeMode(0,QHeaderView.ResizeMode.Stretch); self.tree.itemChanged.connect(self.changed); tl.addWidget(self.tree)
        for names in [[('Add group',self.add_group),('Add activity',self.add_task),('Delete',self.delete_task)],[('Move up',lambda:self.move(-1)),('Move down',lambda:self.move(1)),('Group colour',self.group_color)]]:
            row=QHBoxLayout(); tl.addLayout(row)
            for n,f in names:self.button(row,n,f)
        tl.addWidget(QLabel('Double-click cells to edit. Start and end are inclusive.'))
        ms=QWidget(); ml=QVBoxLayout(ms); tabs.addTab(ms,'Milestones'); self.ms=QTableWidget(0,3); self.ms.setHorizontalHeaderLabels(['Period end','Label','Colour']); self.ms.horizontalHeader().setSectionResizeMode(1,QHeaderView.ResizeMode.Stretch); self.ms.itemChanged.connect(self.changed); ml.addWidget(self.ms); row=QHBoxLayout(); ml.addLayout(row); self.button(row,'Add milestone',lambda:self.add_ms(1,'Milestone','#A65C25')); self.button(row,'Delete',self.del_ms)
        style=QWidget(); sf=QFormLayout(style); scroll=QScrollArea(); scroll.setWidgetResizable(True); scroll.setWidget(style); tabs.addTab(scroll,'Appearance')
        defaults={**DEFAULTS,'background':'#FFFFFF','text_color':'#202020','grid_color':'#D5D5D5','shading_color':'#E9EEF3','bar_alpha':.9,'title_size':18,'subtitle_size':12}; defaults.pop('formats')
        for k,v in defaults.items(): self.field(sf,self.styles,k,k.replace('_',' ').capitalize(),v)
        self.formats={}
        for fmt in ['png','svg','pdf']:
            cb=QCheckBox(fmt.upper()); cb.setChecked(True); sf.addRow('Export format',cb); self.formats[fmt]=cb
        self.preview=QWidget(); self.pl=QVBoxLayout(self.preview); split.addWidget(self.preview); split.setSizes([540,960]); self.status=QLabel(); layout.addWidget(self.status)
        self.load(json.loads(Path(__file__).with_name('example_project.json').read_text(encoding='utf-8')))
    def button(self,layout,label,fn):
        b=QPushButton(label); b.clicked.connect(fn); layout.addWidget(b)
    def field(self,form,store,key,label,v):
        if isinstance(v,bool): w=QCheckBox(); w.setChecked(v); w.toggled.connect(self.changed)
        elif isinstance(v,int): w=QSpinBox(); w.setRange(1,1200 if key=='dpi' else 500); w.setValue(v); w.valueChanged.connect(self.changed)
        elif isinstance(v,float): w=QDoubleSpinBox(); w.setRange(.05,1 if key in ('bar_alpha','bar_height') else 40); w.setSingleStep(.05); w.setValue(v); w.valueChanged.connect(self.changed)
        else: w=QLineEdit(v); w.textChanged.connect(self.changed)
        store[key]=w; form.addRow(label,w)
    def value(self,w): return w.isChecked() if isinstance(w,QCheckBox) else w.value() if isinstance(w,(QSpinBox,QDoubleSpinBox)) else w.text()
    def assign(self,w,v):
        if isinstance(w,QCheckBox):w.setChecked(v)
        elif isinstance(w,(QSpinBox,QDoubleSpinBox)):w.setValue(v)
        else:w.setText(str(v))
    def item(self,values):
        it=QTreeWidgetItem([str(v) for v in values]); it.setFlags(it.flags()|Qt.ItemFlag.ItemIsEditable); return it
    def group(self):
        it=self.tree.currentItem(); return (it.parent() or it) if it else None
    def add_group(self):
        g=self.item(['New group','','','','']); self.tree.addTopLevelItem(g); g.addChild(self.item(['New activity',1,1,'',''])); g.setExpanded(True); self.tree.setCurrentItem(g); self.changed()
    def add_task(self):
        g=self.group()
        if g is None:self.add_group(); return
        it=self.item(['New activity',1,1,'','']); g.addChild(it); g.setExpanded(True); self.tree.setCurrentItem(it); self.changed()
    def delete_task(self):
        it=self.tree.currentItem()
        if it:
            if it.parent():it.parent().removeChild(it)
            else:self.tree.takeTopLevelItem(self.tree.indexOfTopLevelItem(it))
            self.changed()
    def move(self,d):
        it=self.tree.currentItem()
        if not it:return
        p=it.parent(); idx=p.indexOfChild(it) if p else self.tree.indexOfTopLevelItem(it); n=p.childCount() if p else self.tree.topLevelItemCount()
        if 0<=idx+d<n:
            if p:p.insertChild(idx+d,p.takeChild(idx))
            else:self.tree.insertTopLevelItem(idx+d,self.tree.takeTopLevelItem(idx))
            self.tree.setCurrentItem(it); it.setExpanded(True); self.changed()
    def group_color(self):
        g=self.group()
        if g:
            c=QColorDialog.getColor(parent=self)
            if c.isValid():g.setText(3,c.name())
    def add_ms(self,p,label,c):
        r=self.ms.rowCount(); self.ms.insertRow(r)
        for i,v in enumerate([p,label,c]):self.ms.setItem(r,i,QTableWidgetItem(str(v)))
        self.changed()
    def del_ms(self):
        if self.ms.currentRow()>=0:self.ms.removeRow(self.ms.currentRow()); self.changed()
    def load(self,p):
        self.loading=True
        try:
            for k,w in self.fields.items():self.assign(w,' | '.join(p.get(k,[])) if k=='period_labels' else p.get(k,12 if k=='total_periods' else ''))
            for k,w in self.styles.items():
                if k in p.get('style',{}):self.assign(w,p['style'][k])
            for k,w in self.formats.items():w.setChecked(k in p.get('style',{}).get('formats',['png','svg','pdf']))
            self.tree.clear(); self.ms.setRowCount(0)
            for g in p['groups']:
                it=self.item([g['title'],'','',g.get('color',''),g.get('legend','')]); self.tree.addTopLevelItem(it)
                for a in g['activities']:it.addChild(self.item([*a,'','']))
                it.setExpanded(True)
            for m in p.get('milestones',[]):self.add_ms(m['period'],m['label'],m.get('color','#A65C25'))
        finally:self.loading=False
        self.refresh()
    def project(self):
        p={k:self.value(w) for k,w in self.fields.items()}; labels=p.pop('period_labels');
        if labels.strip():p['period_labels']=[x.strip() for x in labels.split('|')]
        p['style']={k:self.value(w) for k,w in self.styles.items()}; p['style']['formats']=[k for k,w in self.formats.items() if w.isChecked()]; p['groups']=[]; p['milestones']=[]
        for i in range(self.tree.topLevelItemCount()):
            g=self.tree.topLevelItem(i); obj={'title':g.text(0),'activities':[]}
            for col,key in [(3,'color'),(4,'legend')]:
                if g.text(col).strip():obj[key]=g.text(col).strip()
            for j in range(g.childCount()):
                a=g.child(j); obj['activities'].append([a.text(0),int(a.text(1)),int(a.text(2))])
            p['groups'].append(obj)
        for r in range(self.ms.rowCount()):
            vals=[self.ms.item(r,c).text() if self.ms.item(r,c) else '' for c in range(3)]; p['milestones'].append(dict(period=int(vals[0]),label=vals[1],color=vals[2] or '#A65C25'))
        return p
    def changed(self,*args):
        if not self.loading and self.live.isChecked():self.timer.start(300)
    def refresh(self):
        self.timer.stop()
        try:
            p=self.project(); fig=create_gantt(p,show=False,export=False); canvas=FigureCanvasQTAgg(fig); toolbar=NavigationToolbar2QT(canvas,self)
            if self.canvas:self.pl.removeWidget(self.canvas); self.canvas.deleteLater(); self.toolbar.deleteLater(); plt.close(self.fig)
            self.fig,self.canvas,self.toolbar=fig,canvas,toolbar; self.pl.addWidget(toolbar); self.pl.addWidget(canvas,1); canvas.draw_idle(); self.status.setText('Preview up to date')
        except Exception as e:self.status.setText('Preview not updated: '+str(e))
    def new(self):self.load(dict(title='New project',subtitle='',unit='Month',total_periods=12,output='Gantt_Timeline',groups=[dict(title='Work package 1',activities=[['Activity 1',1,3]])]))
    def open(self):
        f,_=QFileDialog.getOpenFileName(self,'Open project','','JSON (*.json)')
        if f:
            try:self.load(json.loads(Path(f).read_text(encoding='utf-8')))
            except Exception as e:QMessageBox.warning(self,'Open failed',str(e))
    def save(self):
        f,_=QFileDialog.getSaveFileName(self,'Save project','project.json','JSON (*.json)')
        if f:
            try:Path(f).write_text(json.dumps(self.project(),indent=2,ensure_ascii=False),encoding='utf-8')
            except Exception as e:QMessageBox.warning(self,'Save failed',str(e))
    def export(self):
        try:
            p=self.project()
            if not p['style']['formats']:raise ValueError('Select at least one export format.')
            f,_=QFileDialog.getSaveFileName(self,'Export base filename',p['output'],'All files (*)')
            if f:
                fig=create_gantt(p,output=f,show=False); plt.close(fig); self.status.setText('Exported: '+f)
        except Exception as e:QMessageBox.warning(self,'Export failed',str(e))

if __name__=='__main__':
    app=QApplication(sys.argv); app.setStyle('Fusion'); app.setStyleSheet('QWidget {background:#20252e;color:#e8edf5;font-size:12px;} QLineEdit,QSpinBox,QDoubleSpinBox,QTreeWidget,QTableWidget {background:#303846;selection-background-color:#376b9d;} QPushButton {background:#36465b;padding:7px;border-radius:4px;} QPushButton:hover {background:#486783;} QHeaderView::section {background:#36465b;padding:5px;} QTabBar::tab {padding:9px;background:#303846;} QTabBar::tab:selected {background:#376b9d;}'); w=Window(); w.show(); sys.exit(app.exec())
