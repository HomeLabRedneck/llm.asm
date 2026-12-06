; drivers/nvidia_gb20x/gb20x_state.inc - GB202 boot buffers (identity-mapped sysmem)
reserve_align 4096
gb_fmc_buf:     resb 0x47000
reserve_align 4096
gb_fmc_params:  resb 4096
reserve_align 4096
gb_cot_pkt:     resb 4096
reserve_align 4096
gb_crashq:      resb 4096
gb_resp:        resb 64
reserve_align 4096
gb_flushbuf:    resb 4096
gb_walk_out:    resq 3
gb_grbuf_pa:    resq 1
