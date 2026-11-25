# Each run under the shared heavy lock, ≤ 30 min, ≤ 5 GB (guard.sh); the result committed and pushed after each.
cd /home/user/wt-hybrid/results/pro_answers/kappa_limit_direct_hybrid.d
S=/tmp/claude-0/-home-user-Tensor-Engine/a5aefe83-6f7b-58c4-a89e-4e4c2e2b31c9/scratchpad
run() {
  log=$1; shift
  [ -f "logs/$log" ] && grep -q "^exit 0" "logs/$log" && return
  flock /tmp/claude-0/heavy.lock ./guard.sh 1800 "logs/$log" "$@"
  git -C /home/user/wt-hybrid add -f "$PWD/logs" && git -C /home/user/wt-hybrid commit -q -m "kappa limit-direct hybrid: $log

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01XPxw9YcTJNYaFnKy9wrmcB" -- "$PWD/logs" && git -C /home/user/wt-hybrid push -q
  echo "DONE $log"
}
for v in gdn kda; do for n in 1024 4096; do run proxy_${v}_B1_${n}_exact.log python -u check_proxy.py $v 1 $n 16 exact; done; done
run bench_gdn.log python -u bench.py gdn 4000
run proxy_gdn_B4_limit.log python -u check_proxy.py gdn 4 limit 4 4000
for n in 1024 2048; do run proxy_gdn_B4_${n}_exact.log python -u check_proxy.py gdn 4 $n 12 exact; done
run limit_model_gdn_V1_P8.log python -u check_limit_model.py $S/gdn.pkl gdn 1 1 8 1
run proxy_kda_B4_limit.log python -u check_proxy.py kda 4 limit 4 4000
run proxy_kda_B4_1024_exact.log python -u check_proxy.py kda 4 1024 12 exact
run proxy_kda_B1_4096.log python -u check_proxy.py kda 1 4096 24
echo QUEUE DONE
