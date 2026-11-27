"""RetiScan v8 source governance: two labeled training cohorts, one unseen external test.

The original FYP protocol requires APTOS + EyePACS for development and original
Messidor-1 only for external testing; Messidor-2 and aggregated/combined sources
are excluded. We do not claim patient-disjoint APTOS or Messidor without IDs.
"""
from pathlib import Path
from collections import defaultdict
import hashlib,json,re,warnings,sqlite3,time,os
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split,GroupShuffleSplit

IMAGE_EXT={'.jpg','.jpeg','.png','.tif','.tiff','.bmp'}
LABEL_EXT={'.csv','.xls','.xlsx'}
TRAINING_SOURCES=('aptos','eyepacs')
EXCLUDE_SLUGS=('eyepacs-aptos-messidor','messidor2','messidor-2','messidor_2','messidor2preprocess')
LABEL_COLUMNS={'aptos':('diagnosis','level','grade'),'eyepacs':('level','diagnosis','grade')}
NAME_COLUMNS=('id_code','image','image_name','image_id','filename','file_name','file','path','name')
ROOT_HINTS={'aptos':('aptos2019','aptos-2019','aptos_2019'),
            'eyepacs':('diabetic-retinopathy-2015-data-colored-resized','eyepacs','diabetic-retinopathy-detection')}

def norm(x):return re.sub('[^a-z0-9]+','_',str(x).lower().strip()).strip('_')
def file_id(x):return Path(str(x).strip().replace('\\','/')).stem.lower()

def list_files(root,extensions):
    root=Path(root)
    if not root.exists():return []
    return [p for p in root.rglob('*') if p.is_file() and p.suffix.lower() in extensions]

def _source_candidate_roots(input_root,source):
    base=Path(input_root)
    found=[]
    if not base.exists():return []
    # Two common Kaggle layouts: /kaggle/input/<dataset> and
    # /kaggle/input/datasets/<author>/<dataset>.
    for p in [base]+[d for d in base.iterdir() if d.is_dir()]:
        found.append(p)
        if p!=base:
            found.extend(q for q in p.iterdir() if q.is_dir())
    nested=base/'datasets'
    if nested.is_dir():
        for owner in nested.iterdir():
            if owner.is_dir():
                found.extend(q for q in owner.iterdir() if q.is_dir())
    unique={str(p):p for p in found}
    hints=ROOT_HINTS[source]
    roots=[p for p in unique.values()
           if any(k in p.name.lower() for k in hints)
           and not any(k in str(p).lower() for k in EXCLUDE_SLUGS)]
    return sorted(roots,key=lambda p:(-int(any(k==p.name.lower() for k in hints)),len(p.parts),str(p)))

def _read_tables(path):
    path=Path(path)
    if path.suffix.lower()=='.csv':
        try:return [(str(path),pd.read_csv(path,low_memory=False))]
        except UnicodeDecodeError:return [(str(path),pd.read_csv(path,encoding='latin1',low_memory=False))]
    xls=pd.ExcelFile(path)
    return [(str(path)+'::'+s,pd.read_excel(xls,sheet_name=s)) for s in xls.sheet_names]

def _image_index(root):
    idx=defaultdict(list)
    for p in list_files(root,IMAGE_EXT):
        if any(tok in norm(x) for x in p.parts for tok in ('mask','segmentation','groundtruth','roi')):continue
        idx[p.stem.lower()].append(p)
    return idx

def _parse_table(raw,source):
    df=raw.copy();df.columns=[norm(c) for c in df.columns]
    name=next((c for c in NAME_COLUMNS if c in df.columns),None)
    lab=next((c for c in LABEL_COLUMNS[source] if c in df.columns),None)
    if name is None or lab is None:return None
    t=df[[name,lab]].rename(columns={name:'image_id',lab:'grade'})
    t=t.dropna(subset=['image_id','grade']).copy()
    t['stem']=t.image_id.map(file_id)
    t.grade=pd.to_numeric(t.grade,errors='coerce')
    t=t.dropna(subset=['grade'])
    t=t[t.grade.isin([0,1,2,3,4])].copy()
    if t.empty:return None
    t.grade=t.grade.astype(int)
    return t

def discover_training_source(input_root,source):
    reports=[];candidates=[]
    for root in _source_candidate_roots(input_root,source):
        idx=_image_index(root)
        if not idx:
            reports.append({'root':str(root),'reason':'no retina images'});continue
        tables=[]
        for f in list_files(root,LABEL_EXT):
            if 'sample_submission' in f.stem.lower():continue
            try:
                for origin,raw in _read_tables(f):
                    t=_parse_table(raw,source)
                    if t is None:continue
                    t['annotation_file']=origin
                    tables.append(t)
            except Exception as ex:
                reports.append({'root':str(root),'file':str(f),'reason':str(ex)[:100]})
        if not tables:
            reports.append({'root':str(root),'reason':'no matching annotation schema'});continue
        df=pd.concat(tables,ignore_index=True)
        grp=df.groupby('stem').grade.nunique()
        if (grp>1).any():raise ValueError(f'{source}: conflicting native grades for image {grp[grp>1].index[:4].tolist()}')
        df=df.drop_duplicates('stem')
        if not df.stem.isin(idx).any():
            reports.append({'root':str(root),'reason':'label IDs do not match images'});continue
        missing=df.loc[~df.stem.isin(idx)]
        ambiguous=df[df.stem.map(lambda x:len(idx[x])>1)]
        if len(missing)>0 or len(ambiguous)>0:
            reports.append({'root':str(root),'reason':f'{len(missing)} missing / {len(ambiguous)} duplicate stems'});continue
        rows=[]
        for x in df.itertuples():
            if source=='eyepacs':
                match=re.fullmatch(r'(.+?)_(left|right)',x.stem)
                if not match:raise ValueError(f'EyePACS filename lacks left/right patient prefix: {x.stem}')
                group='eyepacs:'+match.group(1)
            else:
                group='aptos:image_only:'+x.stem
            rows.append({'dataset':source,'image_id':x.stem,'path':str(idx[x.stem][0]),
                         'label':int(x.grade),'binary':int(x.grade>0),
                         'patient_group':group,'patient_id_verified':source=='eyepacs'})
        mf=pd.DataFrame(rows)
        candidates.append((len(mf),str(root),mf,sorted(df.annotation_file.unique().tolist())))
        reports.append({'root':str(root),'matched_images':len(mf)})
    if not candidates:
        raise FileNotFoundError(f'{source}: no complete matched dataset found. Candidates: {json.dumps(reports[:12])}')
    candidates.sort(key=lambda x:(-x[0],x[1]))
    n,root,manifest,files=candidates[0]
    print(f'  {source.upper()} matched {n:,} graded images: {root}')
    return manifest,{'root':root,'matched':n,'label_files':files,'alternatives':reports[:12]}

def _sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def _sha256_with_cache(paths,results_dir):
    """Parallel SHA256 file reads, single-writer SQLite, cached by path/size/mtime.
    This stage is CPU/I-O heavy but runs only once for an unchanged cohort.
    """
    out=Path(results_dir);out.mkdir(parents=True,exist_ok=True)
    con=sqlite3.connect(str(out/'sha256_cache.sqlite3'))
    con.execute('CREATE TABLE IF NOT EXISTS hashes (path TEXT PRIMARY KEY, size INTEGER NOT NULL, mtime_ns INTEGER NOT NULL, sha256 TEXT NOT NULL)')
    con.commit()
    all_paths=list(dict.fromkeys(str(p) for p in paths))
    lookup={};missing=[];cache_hits=0;t0=time.monotonic()
    try:
        for path in all_paths:
            stat=Path(path).stat()
            row=con.execute('SELECT sha256 FROM hashes WHERE path=? AND size=? AND mtime_ns=?',(path,stat.st_size,stat.st_mtime_ns)).fetchone()
            if row:
                lookup[path]=row[0];cache_hits+=1
            else:missing.append((path,stat.st_size,stat.st_mtime_ns))
        print(f'SHA256 audit: {cache_hits:,} cached, {len(missing):,} to hash. CPU stage, GPU idle is normal.',flush=True)
        def read_job(entry):return entry,_sha(entry[0])
        threads=min(6,max(1,(os.cpu_count() or 2)-1))
        with ThreadPoolExecutor(max_workers=threads) as pool:
            for i,(entry,digest) in enumerate(pool.map(read_job,missing),1):
                path,size,mtime_ns=entry
                lookup[path]=digest
                con.execute('INSERT OR REPLACE INTO hashes(path,size,mtime_ns,sha256) VALUES (?,?,?,?)',(path,size,mtime_ns,digest))
                if i%500==0 or i==len(missing):
                    con.commit()
                    print(f'  hashed {i:,}/{len(missing):,} | {round((time.monotonic()-t0)/60,1)} min | {threads} I/O workers',flush=True)
        con.commit()
    finally:con.close()
    return lookup,{'unique_files_hashed':len(all_paths),'cache_hits':cache_hits,'cache_db':'sha256_cache.sqlite3'}


def _write_conflict_gallery(frame, destination, limit=12):
    """Make a small audit gallery; every image shown is a known conflicting exemplar."""
    if frame.empty:return
    try:
        from PIL import Image,ImageDraw
        hashes=frame.sha256.drop_duplicates().head(limit)
        width,height=340,250
        canvas=Image.new('RGB',(width*3,height*((len(hashes)+2)//3)),(250,250,250))
        draw=ImageDraw.Draw(canvas)
        for j,hashval in enumerate(hashes):
            group=frame[frame.sha256.eq(hashval)]
            path=group.iloc[0].path
            x,y=(j%3)*width,(j//3)*height
            with Image.open(path) as im:
                im=im.convert('RGB');im.thumbnail((width-16,height-75))
                canvas.paste(im,(x+8+(width-16-im.width)//2,y+6))
            labels=','.join(f'{d}:{int(g)}' for d,g in group[['dataset','label']].drop_duplicates().itertuples(index=False,name=None))
            draw.text((x+8,y+height-58),f'SHA256 {hashval[:14]}...',fill=(20,20,20))
            draw.text((x+8,y+height-39),f'Labels: {labels[:49]}',fill=(130,0,0))
        canvas.save(destination)
    except Exception as exc:
        warnings.warn(f'Could not generate conflict gallery: {exc}')


def audit_hashes(df, enabled, results_dir=None, max_quarantine_fraction=0.10):
    """Audit BEFORE train/val/test splitting, quarantine contradictions.

    - Different labels for identical bytes: quarantine ALL copies, no relabeling.
    - Images occurring in different source datasets: quarantine ALL copies,
      even when labels agree, to protect source-level comparisons.
    - Within-source exact duplicates with agreeing labels: retain one copy.
    Generates a full audit before any decision to halt for excessive exclusions.
    """
    result=df.reset_index(drop=True).copy()
    out=Path(results_dir or Path.cwd())
    out.mkdir(parents=True,exist_ok=True)
    if not enabled:
        warnings.warn('SHA256 disabled: exact image leakage audit NOT verified')
        return result,{'exact_duplicate_count':None,'enabled':False,
                       'WARNING':'duplicate label conflicts and exact train-test leakage not ruled out'}
    fingerprints,cache_info=_sha256_with_cache(result.path,out)
    result['sha256']=result.path.map(lambda p:fingerprints[str(p)])
    grp=result.groupby('sha256',sort=False)
    summary=grp.agg(n_rows=('sha256','size'),n_grades=('label','nunique'),
                    n_binary=('binary','nunique'),n_sources=('dataset','nunique'))
    repeated=set(summary.index[summary.n_rows>1])
    conflicting=set(summary.index[(summary.n_grades>1)|(summary.n_binary>1)])
    cross_source=set(summary.index[summary.n_sources>1])
    quarantine_hashes=conflicting|cross_source
    duplicate_rows=result[result.sha256.isin(repeated)].copy()
    def reason(hashval):
        if hashval in conflicting:return 'CONFLICTING_LABELS_QUARANTINED'
        if hashval in cross_source:return 'CROSS_DATASET_DUPLICATE_QUARANTINED'
        return 'IDENTICAL_LABEL_DEDUPLICATED'
    if not duplicate_rows.empty:
        duplicate_rows['audit_reason']=duplicate_rows.sha256.map(reason)
        duplicate_rows.sort_values(['audit_reason','sha256','dataset','image_id']).to_csv(
            out/'duplicate_image_audit.csv',index=False)
    else:
        result.iloc[:0].to_csv(out/'duplicate_image_audit.csv',index=False)
    quarantine=result[result.sha256.isin(quarantine_hashes)].copy()
    quarantine['audit_reason']=quarantine.sha256.map(reason)
    quarantine.sort_values(['audit_reason','sha256','dataset','image_id']).to_csv(
        out/'quarantined_label_conflicts_and_source_overlap.csv',index=False)
    conflicting_rows=quarantine[quarantine.sha256.isin(conflicting)]
    _write_conflict_gallery(conflicting_rows,out/'conflicting_duplicate_examples.png')
    retained=result[~result.sha256.isin(quarantine_hashes)].copy()
    retained=retained.sort_values(['sha256','dataset','patient_group','image_id'])
    dup_removed=int(retained.sha256.duplicated().sum())
    retained=retained.drop_duplicates('sha256',keep='first').reset_index(drop=True)
    counts_before=result.dataset.value_counts().to_dict()
    counts_after=retained.dataset.value_counts().to_dict()
    counts_quarantine=quarantine.dataset.value_counts().to_dict()
    fractions={src:counts_quarantine.get(src,0)/n for src,n in counts_before.items()}
    report={'enabled':True,'policy':'quarantine contradictory labels and cross-source identical bytes; deduplicate agreeing within-source copies',
            'records_before':len(result),'records_after':len(retained),
            'exact_duplicate_groups':len(repeated),'conflicting_label_groups':len(conflicting),
            'cross_source_groups':len(cross_source),'quarantined_groups':len(quarantine_hashes),
            'quarantined_records':len(quarantine),'deduplicated_agreeing_records':dup_removed,
            'exact_duplicate_count':len(result)-len(retained),
            'counts_before':counts_before,'counts_after':counts_after,
            'quarantined_per_dataset':counts_quarantine,'quarantine_fraction_per_dataset':fractions,
            'max_quarantine_fraction':max_quarantine_fraction,
            'audit_files':['duplicate_image_audit.csv','quarantined_label_conflicts_and_source_overlap.csv',
                           'conflicting_duplicate_examples.png','sha256_cache.sqlite3'],**cache_info}
    (out/'duplicate_audit_summary.json').write_text(json.dumps(report,indent=2,default=str))
    print('=== EXACT DUPLICATE / LABEL INTEGRITY AUDIT ===',flush=True)
    print(f' Identical-byte groups: {len(repeated):,}; label-conflicting groups: {len(conflicting):,}; '
          f'cross-source groups: {len(cross_source):,}',flush=True)
    print(f' Quarantined ambiguous/cross-source records: {len(quarantine):,}; '
          f'deduplicated same-label records: {dup_removed:,}',flush=True)
    print(' Exclusions by source:',counts_quarantine,flush=True)
    print(' Reports saved under:',out,flush=True)
    if any(fraction>max_quarantine_fraction for fraction in fractions.values()):
        raise RuntimeError('AUDIT QUALITY GATE: more than '
                           f'{max_quarantine_fraction:.0%} of at least one dataset was quarantined. '
                           'Open duplicate_audit_summary.json and duplicate_image_audit.csv; '
                           'source/label integrity needs review before training. All evidence is saved.')
    if set(retained.dataset)!=set(TRAINING_SOURCES):
        raise RuntimeError('All records from one training dataset were quarantined; inspect duplicate audit evidence')
    if any(retained[retained.dataset.eq(src)].label.nunique()<2 for src in TRAINING_SOURCES):
        raise RuntimeError('Quarantine left a source with fewer than two DR grades; manual review required')
    return retained,report

def _split(df,source,seed):
    if source=='eyepacs':
        g=GroupShuffleSplit(n_splits=1,test_size=0.15,random_state=seed)
        it,ie=next(g.split(df,groups=df.patient_group))
        trv,te=df.iloc[it],df.iloc[ie]
        g=GroupShuffleSplit(n_splits=1,test_size=0.15/0.85,random_state=seed+1)
        it,iv=next(g.split(trv,groups=trv.patient_group))
        tr,va=trv.iloc[it],trv.iloc[iv]
    else:
        if (df.label.value_counts()<3).any():raise ValueError('APTOS has insufficient per-grade records')
        trv,te=train_test_split(df,test_size=.15,random_state=seed,stratify=df.label)
        tr,va=train_test_split(trv,test_size=.15/.85,random_state=seed+1,stratify=trv.label)
    return {n:a.reset_index(drop=True) for n,a in [('train',tr),('val',va),('test',te)]}

def _select_fast_pilot(rows, source, max_per_grade, seed):
    """Reproducibly select a bounded training *cohort* BEFORE costly image I/O.

    EyePACS groups are expanded to include both eyes whenever available.
    No original grade is relabeled, and group separation is enforced later.
    This is a development pilot, not a full-dataset experiment.
    """
    if max_per_grade is None:
        return rows.reset_index(drop=True)
    selected=[]
    for grade in range(5):
        candidates=rows[rows.label.eq(grade)]
        if len(candidates)==0:
            raise ValueError(f'{source}: grade {grade} absent from source')
        take=min(int(max_per_grade),len(candidates))
        selected.append(candidates.sample(n=take,random_state=seed+grade*197+ (0 if source=='aptos' else 10000)))
    picked=pd.concat(selected,ignore_index=True)
    if source=='eyepacs':
        # Keep both eyes of a patient in the selected cohort and later in one split.
        picked=rows[rows.patient_group.isin(set(picked.patient_group))]
    picked=picked.drop_duplicates('path').reset_index(drop=True)
    print(f' PILOT {source}: {len(rows):,} total source records -> {len(picked):,} selected; '
          f'by grade={picked.label.value_counts().sort_index().to_dict()}',flush=True)
    return picked

def prepare_training(input_root,results_dir,seed=42,sha256=True,pilot_limit_per_grade=None):
    out=Path(results_dir);out.mkdir(parents=True,exist_ok=True)
    mf=[];provenance={}
    for src in TRAINING_SOURCES:
        rows,info=discover_training_source(input_root,src)
        before=len(rows)
        rows=_select_fast_pilot(rows,src,pilot_limit_per_grade,seed)
        mf.append(rows)
        provenance[src]={**info,'original_matched':before,'selected_before_dedup':len(rows)}
    combined,dedup=audit_hashes(pd.concat(mf,ignore_index=True),sha256,results_dir=out)
    parts={name:[] for name in ('train','val','test')}
    for src in TRAINING_SOURCES:
        x=combined[combined.dataset==src]
        for name,sub in _split(x,src,seed).items():parts[name].append(sub)
    splits={name:pd.concat(v,ignore_index=True) for name,v in parts.items()}
    for a,b in (('train','val'),('train','test'),('val','test')):
        for c in ('path','patient_group')+ (('sha256',) if sha256 else ()):
            if set(splits[a][c])&set(splits[b][c]):raise RuntimeError(f'Leakage {a}/{b}/{c}')
    audit={'protocol':'APTOS+EyePACS train/val/test, Messidor-1 external locked',
           'sources':provenance,'dedup':dedup,
           'experiment_scope':('FAST_PILOT_SUBSET_NOT_FULL_FYP' if pilot_limit_per_grade is not None else 'FULL_COHORT'),
           'max_per_source_grade':pilot_limit_per_grade,
           'patient_independence':{'eyepacs':True,'aptos':'unverifiable without subject IDs'},
           'split_counts':{k:len(v) for k,v in splits.items()}}
    for n,x in splits.items():x.to_csv(out/f'{n}_manifest.csv',index=False)
    (out/'training_dataset_audit.json').write_text(json.dumps(audit,indent=2,default=str))
    return splits,audit

ERRATA={'20051020_63045_0100_pp':0,'20051020_64007_0100_pp':3,
        '20051020_63936_0100_pp':1,'20060523_48477_0100_pp':3}

def _is_original_messidor(path):
    s=str(path).lower()
    return ('messidor' in s or re.search(r'/base[1-3][1-4]/',s)) and not any(x in s for x in EXCLUDE_SLUGS)

def discover_original_messidor(input_root,results_dir,sha256_training=None,minimum_coverage=0.90):
    """Official original 0-3 Messidor-1 only. No automatic licensing bypass.

    Require a convincing official-like set of at least 1000 unique images, with
    90% matched grading workbooks, from paths that are not Messidor-2 or mixed.
    """
    out=Path(results_dir);out.mkdir(parents=True,exist_ok=True)
    base=Path(input_root)
    diagnostic={'status':'PENDING_OFFICIAL_MESSIDOR_1','images_indexed':0,
                'annotation_workbooks':[],'reason':'Original Messidor-1 workbooks and images not verified.'}
    paths=list_files(base,IMAGE_EXT)
    imgs=[p for p in paths if _is_original_messidor(p) and not any(t in norm(x) for x in p.parts for t in ('mask','roi','segmentation','groundtruth'))]
    idx=defaultdict(list)
    for p in imgs:idx[p.stem.lower()].append(p)
    diagnostic['images_indexed']=len(imgs)
    books=[p for p in list_files(base,{'.xls','.xlsx'}) if _is_original_messidor(p)]
    diagnostic['annotation_workbooks']=[str(p) for p in books]
    records=[]
    for file in books:
        try:
            for origin,raw in _read_tables(file):
                df=raw.copy();df.columns=[norm(c) for c in df.columns]
                n=next((c for c in ('image_name','image','image_id','filename') if c in df.columns),None)
                l=next((c for c in ('retinopathy_grade','retinopathygrade') if c in df.columns),None)
                if not n or not l:continue
                for name,g in zip(df[n],df[l]):
                    if pd.isna(name) or pd.isna(g):continue
                    stem=file_id(name)
                    try:grade=int(g)
                    except (ValueError,TypeError):continue
                    if grade not in (0,1,2,3):continue
                    records.append((stem,ERRATA.get(stem,grade),origin))
        except Exception as ex:
            diagnostic.setdefault('read_errors',[]).append({'file':str(file),'error':str(ex)[:170]})
    diagnostic['annotation_rows']=len(records)
    if len(idx)>=1000 and len(records)>=1000:
        table=pd.DataFrame(records,columns=['stem','label','annotation_origin'])
        conflicts=table.groupby('stem').label.nunique()
        if (conflicts>1).any():
            diagnostic['reason']='Inconsistent native grade labels for duplicate image IDs'
        else:
            table=table.drop_duplicates('stem')
            match=table[table.stem.isin(idx)].copy()
            ambiguous=match.stem.map(lambda x:len(idx[x])!=1)
            diagnostic['matched']=len(match)
            diagnostic['ambiguous']=int(ambiguous.sum())
            diagnostic['match_coverage']=len(match)/max(1,len(table))
            if len(match)>=1000 and diagnostic['match_coverage']>=minimum_coverage and not ambiguous.any():
                ext=pd.DataFrame([{'dataset':'messidor1_external','image_id':r.stem,'path':str(idx[r.stem][0]),
                                   'label':int(r.label),'binary':int(r.label>0),
                                   'patient_group':'messidor:image_only:'+r.stem,
                                   'patient_id_verified':False} for r in match.itertuples()])
                # Exact audit, never silently share an external image with training.
                if sha256_training is not None and len(sha256_training):
                    exth={_sha(path) for path in ext.path}
                    overlap=exth&set(sha256_training)
                    if overlap:raise RuntimeError(f'External Messidor-1 overlaps training images: {len(overlap)} identical files')
                diagnostic.update({'status':'READY_EXTERNAL_TEST','reason':'Verified filename matches with original 0-3 workbook schema','matched':len(ext)})
                ext.to_csv(out/'messidor1_external_manifest.csv',index=False)
                (out/'messidor1_status.json').write_text(json.dumps(diagnostic,indent=2))
                print('MESSIDOR-1 external dataset READY:',len(ext),'0-3 grades; NO training use')
                return ext,diagnostic
    diagnostic.setdefault('matched',0)
    (out/'messidor1_status.json').write_text(json.dumps(diagnostic,indent=2))
    print('MESSIDOR-1 external dataset PENDING (not used for training).')
    print(' Reason:',diagnostic['reason'],'| Images:',len(idx),'| Workbook records:',len(records))
    return None,diagnostic
