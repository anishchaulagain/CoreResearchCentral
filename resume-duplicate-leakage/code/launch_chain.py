import subprocess, os
os.chdir("/kaggle/working/nirnaya")
D = "NIRNAYA_DATA=/kaggle/working/nirnaya/data"
cmd = (f"{D} NIRNAYA_OUT=/kaggle/working/nirnaya_quick python -u run_quick.py > quick.log 2>&1; echo QUICK_EXIT $? >> chain.log; "
       f"{D} NIRNAYA_OUT=/kaggle/working/nirnaya_outputs python -u run_full.py > full.log 2>&1; echo FULL_EXIT $? >> chain.log")
p = subprocess.Popen(["bash", "-c", cmd], start_new_session=True,
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
open("chain.pid", "w").write(str(p.pid)); print("chain pid", p.pid)
