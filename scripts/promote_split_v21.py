"""Promote the approved V2.1 artefacts from a verified external candidate.
Run from the repository root. Stop other project processes before running.
"""
from pathlib import Path
import os
import shutil
import tempfile

from src.data_loader import load_config, prepare_dataset, sha256_of_file
from src import split_persistence as v1
from src import split_persistence_v21 as v21

OLD = '02f1c7cf78a7fd926c98ac3f1f063e4c033ba01775fd4a549eadb86545922f03'
NEW = 'dd4bb7480d74c170f9a4e2f30146488490eef9665bd3efc761bd351d45527164'
ASSIGNMENT = 'cfc6c9123969129697759538a5e7e236df545d729b2caf6fe66d4f7c3a81b94d'


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def promote():
    root = Path.cwd().resolve()
    backup = root.parent / 'backups' / 'ml-bias-analysis-split-v1'
    candidate = root.parent / 'backups' / 'ml-bias-analysis-split-v21-candidate'
    paths = (*v21.PATHS, v21.SUMMARY)
    require(len(paths) == 5 and len(set(paths)) == 5, 'Unexpected artefact paths')
    require(sha256_of_file(root/v21.SUMMARY) == OLD, 'Active V1 summary mismatch')
    require(sha256_of_file(candidate/v21.SUMMARY) == NEW, 'Candidate summary mismatch')
    for p in paths:
        require(sha256_of_file(root/p) == sha256_of_file(backup/p), f'V1 backup mismatch: {p}')
    config = load_config(root)
    frame, _ = prepare_dataset(config, root)
    v1.verify(root, frame, config)
    result = v21.verify(root, candidate, frame, config)
    require(result['assignment_sha256'] == ASSIGNMENT, 'Candidate assignment mismatch')
    print('Preflight verification: PASSED', flush=True)
    # Prepare every replacement before changing any active file. Staging is on the same volume.
    with tempfile.TemporaryDirectory(prefix='v21_promotion_', dir=root.parent/'backups') as temp:
        stage = Path(temp)
        for p in paths:
            for label, source in [('new', candidate), ('old', backup)]:
                dest = stage/label/p
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source/p, dest)
                require(sha256_of_file(dest) == sha256_of_file(source/p), f'Staging mismatch: {p}')
        v21.verify(root, stage/'new', frame, config)
        try:
            for p in paths:
                os.replace(stage/'new'/p, root/p)
                print('PROMOTED:', p, flush=True)
            for p in paths:
                require(sha256_of_file(root/p) == sha256_of_file(candidate/p), f'Promoted file mismatch: {p}')
            result = v21.verify(root, root, frame, config)
            require(sha256_of_file(root/v21.SUMMARY) == NEW, 'Active summary mismatch')
            require(result['assignment_sha256'] == ASSIGNMENT, 'Active assignment mismatch')
        except BaseException:
            print('Promotion interrupted or failed; restoring V1.', flush=True)
            for p in paths:
                os.replace(stage/'old'/p, root/p)
            v1.verify(root, frame, config)
            print('V1 rollback verification: PASSED', flush=True)
            raise
    print('Active V2.1 verification: PASSED')
    print('Assignment SHA256:', result['assignment_sha256'])
    print('Summary SHA256:', sha256_of_file(root/v21.SUMMARY))
    print('V1 backup and V2.1 candidate retained.')


if __name__ == '__main__':
    promote()
