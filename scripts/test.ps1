$py = "python"
cd $PSScriptRoot\..
& $py evaluate.py --method physics=physics --method fogusion=models/finetuned_ddpm_e2e_clean --save_images 12 --out_dir results/medium_test
& $py evaluate.py --degraded_dir Dense_Fog --method physics=physics --method fogusion=models/finetuned_ddpm_e2e_clean --out_dir results/dense_test
& $py oracle.py --out_dir results/oracle_medium
& $py oracle.py --degraded_dir Dense_Fog --out_dir results/oracle_dense
"TEST DONE"
