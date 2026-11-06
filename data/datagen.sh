#!/bin/bash

start_a=0.1
end_a=0.6
step_a=0.005

executable="./starlin-k2-gr.o"

count=0

val_a=$start_a
while (( $(echo "$val_a <= $end_a" | bc -l) )); do

    val_str_a=$(printf "%.4f" "$val_a")
    res_file="a-${val_str_a}.res"
    inp_file="starlin.dat"

    # Generate .dat and run executable serially to avoid overwrite
    cat > "$inp_file" <<end_of_file
12 20 0.025   logs ( P_min, P_max, dlnP) default 12 15 0.025
1.D-12    0        TOL, JPRINT    default 1.D-6 0
1.       0.     lamda_rel, Pns/ro0 (at transition point)
$val_str_a        4.00e14   0.12         a,rho0,n0   3.  2.7e14   0.17 (default for v=c)
$res_file
end_of_file
    echo "Running with a = $val_str_a -> output: $res_file"
    $executable "$inp_file"

    ((count++))

    val_a=$(echo "$val_a + $step_a" | bc -l)
done

echo "Total combinations generated: $count"
