# Driver settings used for the int8 kernels. Source this after config.sh.
export VK_ICD_FILENAMES="$DRIVER_DIR/install/share/vulkan/icd.d/radeon_icd.x86_64.json"
export ACO_VIOLA_SINK=2 ACO_VIOLA_MIN_WAVES=8 ACO_VIOLA_SPLITDOT=1
export ACO_VIOLA_ILP_FILL=1 ACO_VIOLA_ILP_NOVCL=1 ACO_VIOLA_ILP_WIN=32
export RADV_VIOLA_ML_RAW=1 RADV_VIOLA_ML_MAX_TERMS=128 RADV_VIOLA_ML_FLUSH_PK=2
