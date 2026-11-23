import os, zipfile, glob
R = 'C:/Users/Student5/Projects/LAKV_runs/'
name = 'LAKV_runs_backup_2026-11-20.zip'
BS = chr(92)
files = []; skipped = []
def add(p, arc):
    if os.path.getsize(p) > 200 * 1024 * 1024:
        skipped.append((p, os.path.getsize(p))); return
    files.append((p, arc))
for ext in ('md', 'txt'):
    for p in sorted(glob.glob(R + '*.' + ext)): add(p, os.path.basename(p))
for p in sorted(glob.glob(R + 'sendback/*.tgz')): add(p, 'sendback/' + os.path.basename(p))
for d in sorted(glob.glob(R + 'sendback/s*/')):
    for p in sorted(glob.glob(d + '**/*', recursive=True)):
        if os.path.isfile(p) and p.endswith(('.md', '.txt', '.json', '.csv')):
            add(p, os.path.relpath(p, R).replace(BS, '/'))
with zipfile.ZipFile(R + name, 'w', zipfile.ZIP_DEFLATED) as z:
    for p, a in files: z.write(p, a)
print('files', len(files), 'skipped', skipped)
print('zip MB', round(os.path.getsize(R + name) / 1e6, 1))
