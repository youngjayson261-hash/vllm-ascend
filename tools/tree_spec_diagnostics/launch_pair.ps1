param(
  [string]$Out, [string]$A, [string]$PA, [string]$TA, [string]$DA, [string]$SA, [string]$EVA = '',
  [string]$B, [string]$PB, [string]$TB, [string]$DB, [string]$SB, [string]$EVB = '',
  [switch]$ProfA, [switch]$ProfB, [switch]$OnlyA, [switch]$OnlyB, [switch]$NoSetup, [switch]$LaunchA, [switch]$LaunchB
)
# generates a bash script that (re)creates and launches up to two v2 cases on device pairs 2,7 / 4,5
$patch = @()
if ($ProfA) { $patch += "docker exec `$C bash -c `"python3 -c \`"import json;p='`$W/cases/$A/launch.json';d=json.load(open(p));d['profile_warmup']=True;json.dump(d,open(p,'w'),indent=2);print('profile_warmup set for $A')\`"`"" }
if ($ProfB) { $patch += "docker exec `$C bash -c `"python3 -c \`"import json;p='`$W/cases/$B/launch.json';d=json.load(open(p));d['profile_warmup']=True;json.dump(d,open(p,'w'),indent=2);print('profile_warmup set for $B')\`"`"" }
$patchTxt = ($patch -join "; `n")
$setup = @()
if (-not $NoSetup) {
  if (-not $OnlyB) { $setup += "rm -rf `$R/cases/$A 2>&1" }
  if (-not $OnlyA) { $setup += "rm -rf `$R/cases/$B 2>&1" }
  $setupTxt = ($setup -join "; ")
  $cmds = @()
  if (-not $OnlyB) { $cmds += "python3 dv_setup_case_v2.py $A $PA $TA $DA $SA 2>&1 | tail -1" }
  if (-not $OnlyA) { $cmds += "python3 dv_setup_case_v2.py $B $PB $TB $DB $SB 2>&1 | tail -1" }
  $setupTxt += "; `necho == setup; `ndocker exec `$C bash -c `"cd `$W && " + ($cmds -join "; ") + "`""
} else { $setupTxt = "echo == setup skipped" }
$launch = @()
if ($LaunchA) { $launch += "docker exec `$C bash -c `"cd `$W/cases/$A && ${EVA}setsid nohup python3 run_case_compat.py > run.out 2>&1 < /dev/null & sleep 3; echo launched $A`"`n sleep 20" }
if ($LaunchB) { $launch += "docker exec `$C bash -c `"cd `$W/cases/$B && ${EVB}setsid nohup python3 run_case_compat.py > run.out 2>&1 < /dev/null & sleep 3; echo launched $B`"`n sleep 8" }
$launchTxt = ($launch -join "; `n")
$s = @"
set +e
R=/mnt/share/l00944045/tree148-20261029/dv-gear-prose-20261130-a1
W=/workspace/dv-gear-prose-20261130-a1
C=codex-p25b-rebase-148-20261121
date -u
echo "== leftover check"
docker exec `$C bash -c 'ps -eo pid,etime,args | grep -E "run_case_compat" | grep -v grep | cut -c1-100'
if docker exec `$C bash -c 'ps -eo args | grep -E "run_case_compat" | grep -v grep -q'; then echo "BUSY: run_case_compat still running; abort"; exit 0; fi
$setupTxt
$patchTxt
echo "== launch"
$launchTxt
echo "== procs"; docker exec `$C bash -c 'ps -eo pid,etime,args | grep -E "run_case_compat" | grep -v grep | cut -c1-100'
"@
[IO.File]::WriteAllText($Out, $s.Replace("`r`n","`n"), (New-Object System.Text.UTF8Encoding $false))
"wrote $Out"