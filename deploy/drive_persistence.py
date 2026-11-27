"""RetiScan-AI v12: verified persistent checkpoint storage for Google Colab.

Tries Drive API first because Drive FUSE mounts can fail; falls back to Drive mount.
Every upload is checked against the remote MD5/size (API) or local SHA-256 (mount).
No training is authorized before the storage probe succeeds.
"""
from pathlib import Path
import hashlib, io, json, os, shutil, tempfile, time


def file_digest(path, kind='md5'):
    h = hashlib.new(kind)
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


class DriveStore:
    def __init__(self, folder_name='RetiScan_AI_Final_Recovery', retries=3):
        self.folder_name = folder_name
        self.retries = int(retries)
        self.mode = None
        self.root = None
        self.service = None
        self.root_id = None
        self._folder_ids = {}
        self.diagnostics = []

    def connect_or_raise(self):
        try:
            from google.colab import auth
            auth.authenticate_user()
            import google.auth
            from googleapiclient.discovery import build
            creds, _ = google.auth.default(scopes=['https://www.googleapis.com/auth/drive'])
            self.service = build('drive', 'v3', credentials=creds, cache_discovery=False)
            self.service.files().list(page_size=1, fields='nextPageToken,files(id)').execute()
            self.root_id = self._api_folder(self.folder_name, parent='root')
            self.mode = 'api'
            self.diagnostics.append('Drive API connected and writable')
            self.probe()
            return self
        except Exception as exc:
            self.diagnostics.append(f'Drive API: {type(exc).__name__}: {str(exc)[:300]}')
            self.service = None
            self.root_id = None
        try:
            from google.colab import drive
            drive.mount('/content/drive', force_remount=False)
            self.root = Path('/content/drive/MyDrive') / self.folder_name
            self.root.mkdir(parents=True, exist_ok=True)
            self.mode = 'mount'
            self.probe()
            self.diagnostics.append('Drive filesystem mount connected and writable')
            return self
        except Exception as exc:
            self.diagnostics.append(f'Drive mount: {type(exc).__name__}: {str(exc)[:300]}')
            self.root = None
            self.mode = None
            raise RuntimeError('STOP BEFORE COMPUTE: Neither Drive API nor Drive mount can write and verify files. '
                               'Resolve Colab Google-account authorization before training. Details: '
                               + ' | '.join(self.diagnostics)) from exc

    def _api_folder(self, name, parent=None):
        if parent is None:
            parent = self.root_id
        key = (parent, name)
        if key in self._folder_ids:
            return self._folder_ids[key]
        escape = name.replace('\\', '\\\\').replace("'", "\\'")
        q = f"name = '{escape}' and mimeType = 'application/vnd.google-apps.folder' and '{parent}' in parents and trashed = false"
        res = self.service.files().list(q=q, fields='nextPageToken,files(id,name)',page_size=100).execute()
        if res.get('files'):
            folder_id = res['files'][0]['id']
        else:
            obj = self.service.files().create(body={'name':name, 'mimeType':'application/vnd.google-apps.folder',
                                                    'parents':[parent]},fields='id').execute()
            folder_id = obj['id']
        self._folder_ids[key] = folder_id
        return folder_id

    def _folder_for(self, parts):
        folder_id = self.root_id
        for part in parts:
            folder_id = self._api_folder(part, folder_id)
        return folder_id

    def _api_find(self, rel):
        p = Path(rel)
        parent = self._folder_for(p.parts[:-1])
        esc = p.name.replace('\\', '\\\\').replace("'", "\\'")
        q = f"name = '{esc}' and '{parent}' in parents and trashed = false"
        files = self.service.files().list(q=q,fields='files(id,name,md5Checksum,size),nextPageToken',page_size=100).execute().get('files',[])
        return (files[0] if files else None), parent

    def probe(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / 'probe.txt'
            f.write_text('retiscan-persistence-probe:' + str(time.time_ns()))
            rel = '_storage_probe.txt'
            self.upload(f, rel)
            assert self.verify(f, rel), 'Remote Drive verification failed'
            self.delete(rel)
        print('PERSISTENCE VERIFIED:',self.folder_name,'backend=',self.mode,flush=True)

    def upload(self, local_path, rel):
        local_path = Path(local_path)
        if not local_path.is_file() or not local_path.stat().st_size:
            raise FileNotFoundError(f'Cannot back up missing/empty file: {local_path}')
        if str(rel).startswith('/') or '..' in Path(rel).parts:
            raise ValueError('Relative Drive path required')
        last_exc = None
        for attempt in range(1,self.retries+1):
            try:
                if self.mode == 'mount':
                    dest = self.root / rel
                    dest.parent.mkdir(parents=True,exist_ok=True)
                    part = dest.with_name(dest.name+'.uploading')
                    shutil.copyfile(local_path,part)
                    if file_digest(local_path,'sha256') != file_digest(part,'sha256'):
                        raise IOError('Drive mount temp copy checksum mismatch')
                    os.replace(part,dest)
                elif self.mode == 'api':
                    from googleapiclient.http import MediaFileUpload
                    item, folder_id = self._api_find(rel)
                    media = MediaFileUpload(str(local_path),mimetype='application/octet-stream',
                                            chunksize=8*1024*1024,resumable=True)
                    if item:
                        request = self.service.files().update(fileId=item['id'],media_body=media,
                                                              fields='id,name,md5Checksum,size')
                    else:
                        request = self.service.files().create(body={'name':Path(rel).name,'parents':[folder_id]},
                                                              media_body=media,fields='id,name,md5Checksum,size')
                    response = None
                    while response is None:
                        _, response = request.next_chunk(num_retries=3)
                else:
                    raise RuntimeError('Not connected to Google Drive')
                if not self.verify(local_path,rel):
                    raise IOError(f'Remote checksum/size mismatch for {rel}')
                return True
            except Exception as exc:
                last_exc=exc
                print(f'DRIVE UPLOAD attempt {attempt}/{self.retries} failed for {rel}: {type(exc).__name__}: {str(exc)[:200]}',flush=True)
                if attempt < self.retries:
                    time.sleep(min(2**attempt,12))
        raise RuntimeError(f'REMOTE BACKUP FAILED after {self.retries} attempts: {rel}: {last_exc}')

    def verify(self, local_path, rel):
        local_path = Path(local_path)
        if self.mode == 'mount':
            dest = self.root / rel
            return (dest.is_file() and dest.stat().st_size == local_path.stat().st_size
                    and file_digest(dest,'sha256') == file_digest(local_path,'sha256'))
        item,_ = self._api_find(rel)
        if not item:
            return False
        metadata = self.service.files().get(fileId=item['id'],fields='id,size,md5Checksum').execute()
        return (int(metadata.get('size',-1)) == local_path.stat().st_size and
                metadata.get('md5Checksum') == file_digest(local_path, 'md5'))

    def exists(self, rel):
        if self.mode=='mount':
            return (self.root/rel).is_file()
        return bool(self._api_find(rel)[0])

    def download(self, rel, local_path):
        local_path = Path(local_path)
        if not self.exists(rel):
            return False
        local_path.parent.mkdir(parents=True, exist_ok=True)
        temp = local_path.with_name(local_path.name+'.downloading')
        if self.mode=='mount':
            shutil.copy2(self.root/rel,temp)
            if file_digest(self.root/rel,'sha256') != file_digest(temp,'sha256'):
                raise IOError('Download checksum mismatch')
        else:
            from googleapiclient.http import MediaIoBaseDownload
            item,_ = self._api_find(rel)
            request=self.service.files().get_media(fileId=item['id'])
            with open(temp,'wb') as f:
                downloader=MediaIoBaseDownload(f,request,chunksize=8*1024*1024)
                done=False
                while not done:
                    _,done=downloader.next_chunk(num_retries=3)
            md5=item.get('md5Checksum')
            if md5 and file_digest(temp,'md5')!=md5:
                raise IOError('Download checksum mismatch')
        os.replace(temp,local_path)
        return True

    def delete(self,rel):
        if self.mode=='mount':
            (self.root/rel).unlink(missing_ok=True)
        elif self.mode=='api':
            item,_=self._api_find(rel)
            if item:
                self.service.files().delete(fileId=item['id']).execute()

    def upload_json(self,obj,rel,workdir):
        path=Path(workdir)/('_drive_upload_'+Path(rel).name)
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(obj,indent=2,default=str))
        self.upload(path,rel)
        return path
