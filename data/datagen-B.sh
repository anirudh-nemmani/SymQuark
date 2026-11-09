#!/bin/bash

## parameter a varies from 0 to 1, we take steps of 0.01
start_a=0.1
end_a=0.8
step_a=0.05

start_rho="3e14"
end_rho="5e14"
step_rho="0.05e14"

executable="./starlin-k2-gr.o"

count=0

val_a=$start_a
val_rho=$start_rho
for val_a in $(seq $start_a $step_a $end_a); do
    for val_rho in $(seq $start_rho $step_rho $end_rho); do

        val_str_a=$(printf "%.3f" "$val_a")
        val_str_rho=$(printf "%.3e" "$val_rho")
        res_file="a-${val_str_a}-rho-${val_str_rho}.res"
        inp_file="starlin.dat"

        # Generate .dat and run executable serially to avoid overwrite
        cat > "$inp_file" <<end_of_file
12 20 0.0025   logs ( P_min, P_max, dlnP) default 12 15 0.025
1.D-12    0        TOL, JPRINT    default 1.D-6 0
1.       0.     lamda_rel, Pns/ro0 (at transition point)
$val_str_a        $val_str_rho   0.12         a,rho0,n0   3.  2.7e14   0.17 (default for v=c)
$res_file
end_of_file
        echo "Running with a = $val_str_a, rho = $val_str_rho → output: $res_file"

        $executable "$inp_file"

        ((count++))

    done
done

echo "Total combinations generated: $count"
