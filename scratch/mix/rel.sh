cd /home/user/Tensor-Engine
for m in "llama dense" "deepseek v4.1" "kimi k3"; do
  PYTHONPATH=/home/user/Tensor-Engine OMP_NUM_THREADS=3 python /tmp/claude-0/s/754469149382/scratchpad/mix/relmix.py "$m"
done
echo ALLDONE
