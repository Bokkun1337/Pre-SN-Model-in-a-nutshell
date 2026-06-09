QUIET = yes

MESA_DIR = /Users/kubo/MESA/mesa-24.08.1

include $(MESA_DIR)/utils/makefile_header

TABLEGEN_SRCS = generate_mesa_eos_table.f90
TABLEGEN_OBJS = $(patsubst %.f90,%.o,$(TABLEGEN_SRCS))
TABLEGEN = ../mesa_eos_tablegen

LIBS_LOCAL =
DEPS_LOCAL =
LOAD_LOCAL =

LIBS_OTHER = eos chem $(LIBS_MESA_NUMERICS)
DEPS_OTHER = $(patsubst %,$(MESA_LIB_DIR)/lib%.$(LIB_SUFFIX),$(LIBS_OTHER))
LOAD_OTHER = -L$(MESA_LIB_DIR) -leos -lchem $(LOAD_MESA_NUMERICS)

all : $(TABLEGEN)

$(TABLEGEN) : $(TABLEGEN_OBJS) $(DEPS_LOCAL) $(DEPS_OTHER)
ifneq ($(QUIET),)
	@echo LOADER $@
	@$(LOADER) $(FCopenmp) -o $@ $(TABLEGEN_OBJS) $(LOAD_LOCAL) $(LOAD_OTHER) $(LD_FLAGS)
else
	$(LOADER) $(FCopenmp) -o $@ $(TABLEGEN_OBJS) $(LOAD_LOCAL) $(LOAD_OTHER) $(LD_FLAGS)
endif

clean:
	-@rm -f *.o *.mod *.smod .depend $(TABLEGEN)

COMPILE = $(FCbasic) $(FCopenmp) $(FCopt) $(FCfree)

%.o: %.f90
ifneq ($(QUIET),)
	@echo COMPILE $<
	@$(TEST_COMPILE) $(COMPILE) $<
else
	$(TEST_COMPILE) $(COMPILE) $<
endif

SRC_PATH = ../src

vpath %.f90 $(SRC_PATH)
vpath %.mod $(MESA_LIB_DIR):$(MESA_DIR)/include

NODEPS = $(or $(filter nodeps,$(MAKECMDGOALS)),$(filter clean,$(MAKECMDGOALS)))

ifeq ($(NODEPS),)

  .depend :
  ifneq ($(QUIET),)
	@echo MAKEDEPF90
	@$(MAKEDEPF90) -I$(SRC_PATH) $(TABLEGEN_SRCS) > .depend
  else
	$(MAKEDEPF90) -I$(SRC_PATH) $(TABLEGEN_SRCS) > .depend
  endif

  -include .depend

endif
