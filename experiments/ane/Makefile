# Invoke from the repository root using make -f experiments/ane/Makefile ane-bench
include Makefile
ANE_DIR ?= ../ane-ds4
.PHONY: ane-bench
ane-bench: $(ANE_DIR)/bench $(ANE_DIR)/head
$(ANE_DIR)/bench: experiments/ane/bench.c experiments/ane/jobs.h experiments/ane/live.h experiments/ane/ple.h experiments/ane/ple_match.h experiments/ane/flow.h experiments/ane/read_ahead.h experiments/ane/pack.h experiments/ane/draft.h experiments/ane/gdn.h ds4.c ds4.h $(filter-out ds4.o,$(CORE_OBJS))
	mkdir -p $(ANE_DIR)
	$(CC) $(CFLAGS) -I. -o $@ $< $(filter-out ds4.o,$(CORE_OBJS)) $(METAL_LDLIBS)
$(ANE_DIR)/head: experiments/ane/head.swift
	mkdir -p $(ANE_DIR)
	xcrun swiftc -O $< -o $@
ane-bench: $(ANE_DIR)/cache
$(ANE_DIR)/cache: experiments/ane/cache.c ds4.h $(CORE_OBJS)
	mkdir -p $(ANE_DIR)
	$(CC) $(CFLAGS) -I. -o $@ $< $(CORE_OBJS) $(METAL_LDLIBS)
ane-bench: $(ANE_DIR)/vision-input tests/test_qwen4_vision
$(ANE_DIR)/vision-input: experiments/ane/vision_input.c ds4_image.o
	mkdir -p $(ANE_DIR)
	$(CC) $(CFLAGS) -I. -o $@ $^ $(METAL_LDLIBS)
ane-bench: $(ANE_DIR)/tower
$(ANE_DIR)/tower: experiments/ane/tower.swift
	mkdir -p $(ANE_DIR)
	xcrun swiftc -O $< -o $@
ane-bench: $(ANE_DIR)/mixed
$(ANE_DIR)/mixed: experiments/ane/mixed.c ds4.h $(CORE_OBJS)
	mkdir -p $(ANE_DIR)
	$(CC) $(CFLAGS) -I. -o $@ $< $(CORE_OBJS) $(METAL_LDLIBS)
ane-bench: $(ANE_DIR)/project
$(ANE_DIR)/project: experiments/ane/project.swift
	mkdir -p $(ANE_DIR)
	xcrun swiftc -O $< -o $@
ane-bench: $(ANE_DIR)/pipeline
$(ANE_DIR)/pipeline: experiments/ane/pipeline.swift
	mkdir -p $(ANE_DIR)
	xcrun swiftc -O $< -o $@
ane-bench: $(ANE_DIR)/restore
$(ANE_DIR)/restore: experiments/ane/restore.c experiments/ane/read_ahead.h ds4.h $(CORE_OBJS)
	mkdir -p $(ANE_DIR)
	$(CC) $(CFLAGS) -I. -o $@ $< $(CORE_OBJS) $(METAL_LDLIBS)
ane-bench: $(ANE_DIR)/schedule
$(ANE_DIR)/schedule: experiments/ane/schedule.c experiments/ane/pack_profile.h experiments/ane/gdn_match.h experiments/ane/read_ahead.h experiments/ane/dispatch.h experiments/ane/pack.h experiments/ane/draft.h experiments/ane/gdn.h ds4.c ds4.h $(filter-out ds4.o,$(CORE_OBJS))
	mkdir -p $(ANE_DIR)
	$(CC) $(CFLAGS) -I. -o $@ $< $(filter-out ds4.o,$(CORE_OBJS)) $(METAL_LDLIBS)
ane-bench: $(ANE_DIR)/ple-worker
$(ANE_DIR)/ple-worker: experiments/ane/ple.swift
	mkdir -p $(ANE_DIR)
	xcrun swiftc -O $< -o $@
ane-bench: $(ANE_DIR)/gdn-worker
$(ANE_DIR)/gdn-worker: experiments/ane/gdn.swift
	mkdir -p $(ANE_DIR)
	xcrun swiftc -O $< -o $@
$(ANE_DIR)/sme.dylib: experiments/ane/sme.c
	mkdir -p $(ANE_DIR)
	xcrun clang -O3 -mcpu=apple-m4 -fblocks -dynamiclib $< -o $@
