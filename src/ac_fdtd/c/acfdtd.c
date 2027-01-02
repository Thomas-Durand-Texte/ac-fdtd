/* The same scheme again, compiled, with the whole time loop inside C.
 *
 * What this exists to test
 * ------------------------
 * NumPy and PyTorch both express one time step as a sequence of whole-array operations --
 * roughly forty passes over memory per step, each one reading and writing arrays far larger
 * than any cache. On a problem where the arithmetic is about one operation per byte moved,
 * that is the cost. Fusing the step into two sweeps -- one for velocity, one for pressure --
 * cuts the traffic to about 48 bytes per cell per step in single precision, and the question
 * this file answers is how much of the hardware's bandwidth that actually buys.
 *
 * Two sweeps and not one: the pressure update needs the *updated* velocity across its whole
 * stencil, so there is a genuine dependency between them. Fusing further needs temporal
 * blocking, which is a different piece of work.
 *
 * Threads: pthreads, not OpenMP
 * -----------------------------
 * OpenMP would be the obvious choice and it was the first one tried. It does not survive
 * contact with PyTorch: torch ships its own copy of libomp, a second runtime in the same
 * process aborts with "found libomp.dylib already initialized", and the documented workaround
 * is a flag that admits it "may silently produce incorrect results". Since both backends are
 * loaded together in the test suite and in any honest benchmark, that is not a tradeoff worth
 * making. A small persistent pthread pool is short, has no external dependency at
 * all -- no libomp to install before the library will build -- and cannot conflict with
 * anyone.
 *
 * Precision is a compile-time choice
 * ----------------------------------
 * REAL is set by the build (-DREAL=float or -DREAL=double) and the library is compiled twice.
 * That keeps one copy of the algorithm rather than two that can drift, and it lets single
 * precision actually halve the memory traffic, which is the entire point of offering it.
 *
 * The struct is a contract
 * ------------------------
 * `acfdtd` is mirrored field for field by a ctypes Structure on the Python side. The two must
 * agree exactly, so `acfdtd_struct_size` exists purely so a test can check that they still do.
 */

#ifdef __APPLE__
#include <sys/sysctl.h>
#endif

#include <stddef.h>
#include <stdint.h>
/* In a browser (wasm_build.py) there is one thread, and no system to ask for another. */
#ifndef __wasm__
#include <pthread.h>
#include <stdatomic.h>
#include <unistd.h>
#endif

#ifndef REAL
#define REAL double
#endif

/* Oxygen, nitrogen, and the classical term's surrogate. One spare. */
#define MAX_RELAXATION 4
#define MAX_THREADS 64

typedef struct {
    int32_t nx, ny, nz;
    int32_t n_relax;
    int64_t n_wall;
    int64_t n_sources;
    int64_t n_receivers;
    int64_t n_steps;
    int64_t source_length;

    REAL vel_coef;    /* dt / (rho dx) */
    REAL pres_coef;   /* rho c^2 dt / dx */
    REAL src_coef;    /* rho c^2 dt */
    REAL relax_scale; /* dt * sum of the relaxation gains */

    REAL *p;
    REAL *vx;
    REAL *vy;
    REAL *vz;
    REAL *psi; /* n_relax planes of nx*ny*nz, one after another */

    REAL relax_decay[MAX_RELAXATION];
    REAL relax_mean[MAX_RELAXATION];
    REAL relax_gain[MAX_RELAXATION];

    /* Absorbing-layer profiles. `cell` is sampled at cell centres and `face` at faces; a
     * velocity component uses `face` on its own axis and `cell` on the other two. All ones
     * when there is no layer, which costs three multiplies per cell and no memory traffic. */
    const REAL *cell[3];
    const REAL *face[3];
    int32_t has_layer;

    const int64_t *wall_index;
    const REAL *wall_from_updated;
    const REAL *wall_from_previous;
    REAL *wall_scratch;

    const int64_t *source_index;
    const REAL *source_signal; /* n_sources rows of source_length */

    const int64_t *receiver_index;
    REAL *recording; /* n_receivers rows of n_steps */

    /* Rigid obstacles, as ac_fdtd.scheme.AcousticFDTD: a face against a solid is held at zero and
     * so is the pressure of a solid cell. The masks are those of acfdtd_scalar, on the interior
     * faces only; when has_rigid is 0 they are placeholders and are never read. */
    const uint8_t *x_open;
    const uint8_t *y_open;
    const uint8_t *z_open;
    const uint8_t *p_keep;
    int32_t has_rigid;
    const int32_t *solid_span; /* as in acfdtd_scalar */

    /* Membranes: all the faces of membrane m, membrane_index[membrane_offset[m] ..
     * membrane_offset[m + 1]) in the velocity array of membrane_axis[m], take membrane_value[m],
     * the velocity along +axis. The caller sets the value before every step, so with a membrane
     * it runs one step per call. */
    int64_t n_membranes;
    const int64_t *membrane_offset;
    const int64_t *membrane_index;
    const int32_t *membrane_axis;
    const REAL *membrane_value;
} acfdtd;

size_t acfdtd_struct_size(void) { return sizeof(acfdtd); }

int acfdtd_is_double(void) { return sizeof(REAL) == sizeof(double); }

/* ---------------------------------------------------------------- the two sweeps ------- */

/* Velocity, with the layer damping folded in.
 *
 * Each cell owns the three faces on its lower side, which is what makes this one loop nest
 * instead of three. The loop bounds, not a conditional, are what hold the wall faces at zero:
 * face 0 on an axis is simply never visited. With obstacles the span of a row that touches them is
 * multiplied by its open factors while it is still in cache, after the damping: the reference's
 * order. */
static void update_velocity(const acfdtd *s, int32_t i_start, int32_t i_end) {
    const int32_t ny = s->ny, nz = s->nz;
    const REAL c = s->vel_coef;

    for (int32_t i = i_start; i < i_end; i++) {
        for (int32_t j = 0; j < ny; j++) {
            const int64_t cell = ((int64_t)i * ny + j) * nz;
            const REAL *p = s->p + cell;
            int32_t low = 0, high = 0; /* every closed face of the row is in there */
            if (s->has_rigid) {
                low = s->solid_span[2 * ((int64_t)i * ny + j)];
                high = s->solid_span[2 * ((int64_t)i * ny + j) + 1];
            }
            const REAL fx = s->cell[0][i], fy = s->cell[1][j];

            REAL *vz = s->vz + ((int64_t)i * ny + j) * (nz + 1);
            const REAL gz = fx * fy;
            for (int32_t k = 1; k < nz; k++)
                vz[k] = (vz[k] - c * (p[k] - p[k - 1])) * (gz * s->face[2][k]);
            if (s->has_rigid) {
                const uint8_t *open = s->z_open + ((int64_t)i * ny + j) * (nz - 1);
                for (int32_t k = low + 1; k < high; k++) vz[k] *= (REAL)open[k - 1];
            }

            if (j >= 1) {
                REAL *vy = s->vy + ((int64_t)i * (ny + 1) + j) * nz;
                const REAL *pj = p - nz;
                const REAL gy = fx * s->face[1][j];
                for (int32_t k = 0; k < nz; k++)
                    vy[k] = (vy[k] - c * (p[k] - pj[k])) * (gy * s->cell[2][k]);
                if (s->has_rigid) {
                    const uint8_t *open = s->y_open + ((int64_t)i * (ny - 1) + j - 1) * nz;
                    for (int32_t k = low; k < high; k++) vy[k] *= (REAL)open[k];
                }
            }

            if (i >= 1) {
                REAL *vx = s->vx + ((int64_t)i * ny + j) * nz;
                const REAL *pi = p - (int64_t)ny * nz;
                const REAL gx = s->face[0][i] * fy;
                for (int32_t k = 0; k < nz; k++)
                    vx[k] = (vx[k] - c * (p[k] - pi[k])) * (gx * s->cell[2][k]);
                if (s->has_rigid) {
                    const uint8_t *open = s->x_open + ((int64_t)(i - 1) * ny + j) * nz;
                    for (int32_t k = low; k < high; k++) vx[k] *= (REAL)open[k];
                }
            }
        }
    }
}

/* Pressure, including the relaxation states. No layer damping here: the wall correction has to
 * see the undamped result, so damping is a separate pass and only when a layer exists. */
static void update_pressure(const acfdtd *s, int32_t i_start, int32_t i_end) {
    const int32_t ny = s->ny, nz = s->nz;
    const int64_t n_cells = (int64_t)s->nx * ny * nz;
    const REAL coef = s->pres_coef;
    const int32_t n_relax = s->n_relax;

    for (int32_t i = i_start; i < i_end; i++) {
        for (int32_t j = 0; j < ny; j++) {
            const int64_t cell = ((int64_t)i * ny + j) * nz;
            REAL *p = s->p + cell;
            const REAL *vx = s->vx + cell;
            const REAL *vx_next = s->vx + cell + (int64_t)ny * nz;
            const REAL *vy = s->vy + ((int64_t)i * (ny + 1) + j) * nz;
            const REAL *vy_next = vy + nz;
            const REAL *vz = s->vz + ((int64_t)i * ny + j) * (nz + 1);

            for (int32_t k = 0; k < nz; k++) {
                const REAL divergence =
                    (vx_next[k] - vx[k]) + (vy_next[k] - vy[k]) + (vz[k + 1] - vz[k]);

                REAL added = s->relax_scale * divergence;
                for (int32_t r = 0; r < n_relax; r++) {
                    REAL *state = s->psi + (int64_t)r * n_cells + cell;
                    const REAL target = s->relax_gain[r] * divergence;
                    const REAL offset = state[k] - target;
                    state[k] = target + s->relax_decay[r] * offset;
                    added += s->relax_mean[r] * offset;
                }
                p[k] += added - coef * divergence;
            }
        }
    }
}

static void damp_pressure(const acfdtd *s, int32_t i_start, int32_t i_end) {
    const int32_t ny = s->ny, nz = s->nz;

    for (int32_t i = i_start; i < i_end; i++) {
        for (int32_t j = 0; j < ny; j++) {
            REAL *p = s->p + ((int64_t)i * ny + j) * nz;
            const REAL g = s->cell[0][i] * s->cell[1][j];
            for (int32_t k = 0; k < nz; k++) p[k] *= g * s->cell[2][k];
        }
    }
}

/* The reference's last act of a step with obstacles: `p[rigid] = 0`, a select so that it is +0. */
static void zero_solid_pressure(const acfdtd *s, int32_t i_start, int32_t i_end) {
    for (int64_t r = (int64_t)i_start * s->ny; r < (int64_t)i_end * s->ny; r++) {
        const int32_t *span = s->solid_span + 2 * r;
        for (int64_t c = r * s->nz + span[0]; c < r * s->nz + span[1]; c++)
            if (s->p_keep[c] == 0) s->p[c] = 0;
    }
}

/* ------------------------------------------------------- the pressure-only variant ----- */

/* The same physics with half the fields.
 *
 * Eliminating velocity from the staggered pair gives the second-order wave equation on
 * pressure alone, stepped over three time levels:
 *
 *     p^{n+1} = 2 p^n - p^{n-1} + (c dt / dx)^2 * laplacian(p^n)
 *
 * It is not an approximation of the pressure-velocity scheme, it *is* that scheme with the
 * intermediate variable removed -- same Courant limit, same dispersion relation, and starting
 * from `p^{-1} = p^0` it reproduces a run with `v^{-1/2} = 0` to the last bit.
 *
 * The point of it is memory traffic. Two cell-sized arrays instead of four, and with the new
 * level written over the oldest one there are three array touches per cell per step against
 * the pressure-velocity form's twelve. On a problem where bandwidth is the whole cost, that is
 * the largest single lever left.
 *
 * What it gives up is everything the first-order system made easy: the impedance wall, the
 * absorbing layer and the relaxation states each need re-deriving as three-level relations. A
 * rigid wall is a mirrored ghost cell, which is what clamping the neighbour offset to zero does
 * below -- and it is exactly what falls out of eliminating a wall face held at zero velocity.
 * The locally-reacting wall is the three-level relation of ac_fdtd.scalar.ScalarFDTD,
 *
 *     (1 + a) p^{n+1} = 2 p^n - (1 - a) p^{n-1} + (c dt / dx)^2 L_N(p^n),   a = (c dt / 2dx) xi,
 *
 * on the wall cells only, with a summed over the faces a corner or edge cell touches. */

typedef struct {
    int32_t nx, ny, nz;
    int64_t n_steps;
    REAL lambda_squared; /* (c dt / dx)^2 */
    REAL *current;
    REAL *previous;

    /* Locally-reacting walls. When n_wall is 0 the room is rigid and the fast sweep runs (unless
     * there are obstacles); any wall at all switches to the exact sweep below. wall_a is
     * a = c dt xi / (2 dx), already summed at edges and corners; wall_scratch holds p^{n-1} at the
     * wall cells, saved before the sweep overwrites `previous`. */
    int64_t n_wall;
    const int64_t *wall_index;
    const REAL *wall_a;
    REAL *wall_scratch;

    /* Soft volume sources, as ac_fdtd.scalar.ScalarFDTD._inject_sources: each adds src_coef times
     * its increment to its cell of the new level, after the wall solve, in insertion order. The
     * increments (ac_fdtd.three_level) are concatenated in `source_pool`; source r owns
     * [source_offset[r], source_offset[r] + source_length[r]), indexed by the global step. */
    int64_t step_offset; /* the global step index of this chunk's first step */
    int32_t at_start;    /* set by the loop: this step is the first of all */
    REAL src_coef;       /* rho c^2 dt */
    int64_t n_sources;
    const int64_t *source_index;
    const int64_t *source_offset;
    const int64_t *source_length;
    const REAL *source_pool;

    /* Pressure receivers: the new level at each cell, after each step (rows of n_steps). */
    int64_t n_receivers;
    const int64_t *receiver_index;
    REAL *recording;

    /* Velocity receivers: only the face difference p[cell] - p[cell - e_axis] of the current level,
     * taken before each step's update (rows of n_steps). The running sum the reference keeps in
     * fp64 is done by the caller, per chunk; a probe on a lower wall or on a face of a solid has
     * velocity_lower = -1 and records 0, its face being closed. On a face of the shell,
     * velocity_stored points to its velocity, which is recorded instead; NULL elsewhere. */
    int64_t n_velocity;
    const int64_t *velocity_cell;
    const int64_t *velocity_lower;
    const REAL *const *velocity_stored;
    REAL *velocity_difference;

    /* Rigid obstacles, as ac_fdtd.scalar.ScalarFDTD: a face is open (factor 1) iff neither of its
     * two cells is solid, and every solid cell's new level is set to 0 at the end of the step.
     * has_rigid is 1 only when the mask has a solid cell; it selects the exact sweep, since the
     * fast one has no per-face factor. x_open is (nx-1)*ny*nz, y_open nx*(ny-1)*nz, z_open
     * nx*ny*(nz-1), each C-ordered; p_keep is nx*ny*nz, 0 on solid cells. When has_rigid is 0
     * these are placeholders and are never read. */
    const uint8_t *x_open;
    const uint8_t *y_open;
    const uint8_t *z_open;
    const uint8_t *p_keep;
    int32_t has_rigid;
    /* Where the solids are, so that the air elsewhere is spared the masks: row (i, j) has every
     * solid cell and every cell with a closed face in [solid_span[2r], solid_span[2r + 1]),
     * r = i ny + j; both are 0 in a row of air only. */
    const int32_t *solid_span;

    /* Membranes: the cells of membrane m, front ones then back ones, are membrane_index
     * [membrane_offset[m] .. membrane_offset[m + 1]). Each gains membrane_value[m] = K du over its
     * membrane_divisor, which is 1 + a in front and -(1 + a) behind. The caller sets the value
     * before every step, so with a membrane it runs one step per call. */
    int64_t n_membranes;
    const int64_t *membrane_offset;
    const int64_t *membrane_index;
    const REAL *membrane_divisor;
    const REAL *membrane_value;

    /* The CFS-CPML shell, as ac_fdtd.scalar.ScalarFDTD._apply_cpml computes it; n_cpml_regions is
     * 0 without one. The shell is
     * cut into disjoint boxes, one per lined wall (the x slabs take the full y-z cross-section, the
     * y slabs fill between the x slabs, the z slabs between both), and each box stores its own
     * cells and every face bordering them, C-ordered over the box with z contiguous: psi_px,
     * psi_py, psi_pz on ni*nj*nk cells, vx and psi_vx on (ni+1)*nj*nk faces, vy and psi_vy on
     * ni*(nj+1)*nk, vz and psi_vz on ni*nj*(nk+1), at the offsets in cpml_region. A face on the
     * border of two boxes (an edge or a corner of the shell) is stored twice; both copies see
     * the same p^n and the same profiles from the same zero start, so they stay equal to the
     * last bit, and no box reads another's storage: a cell only waits for the faces of
     * its own box (open_sweep). The domain's own wall planes (face 0 and face n) are never updated
     * and stay at zero, as there. */
    int64_t n_cpml_regions;
    const int64_t *cpml_region; /* CPML3_COLUMNS entries per region, see the enum below */
    /* The cells inside the shell, all of them without one: [inner[0], inner[1]) x [inner[2],
     * inner[3]) x [inner[4], inner[5]). The wave update stops there, since the shell overwrites it. */
    int32_t inner[6];
    /* The cells (_p) and faces (_v) along z whose layer coefficients are kappa = 1 and a = 0. */
    int32_t z_plain_p[2], z_plain_v[2];
    REAL inverse_dx; /* 1/dx: the CPML gradients carry it explicitly */
    REAL cpml_cv;    /* dt / rho */
    REAL cpml_cp;    /* rho c^2 dt */
    /* Profiles from cpml_axis_profiles_3d: _p at cell centres (n), _v at faces (n + 1). */
    const REAL *kx_p, *bx_p, *ax_p;
    const REAL *ky_p, *by_p, *ay_p;
    const REAL *kz_p, *bz_p, *az_p;
    const REAL *kx_v, *bx_v, *ax_v;
    const REAL *ky_v, *by_v, *ay_v;
    const REAL *kz_v, *bz_v, *az_v;
    REAL *vx, *psi_vx;
    REAL *vy, *psi_vy;
    REAL *vz, *psi_vz;
    REAL *psi_px, *psi_py, *psi_pz;
} acfdtd_scalar;

/* Columns of one row of cpml_region: the box [i0, i1) x [j0, j1) x [k0, k1), its offsets into the
 * cell, x-face, y-face and z-face pools. */
enum {
    CPML3_I0,
    CPML3_I1,
    CPML3_J0,
    CPML3_J1,
    CPML3_K0,
    CPML3_K1,
    CPML3_CELLS,
    CPML3_XFACES,
    CPML3_YFACES,
    CPML3_ZFACES,
    CPML3_COLUMNS
};

size_t acfdtd_scalar_struct_size(void) { return sizeof(acfdtd_scalar); }

static void scalar_sweep(const acfdtd_scalar *s, int32_t i_start, int32_t i_end) {
    const int32_t ny = s->ny, nz = s->nz;
    const int64_t stride_x = (int64_t)ny * nz;
    const int64_t stride_y = nz;
    const REAL scale = s->lambda_squared;

    for (int32_t i = i_start; i < i_end; i++) {
        const int64_t low_x = (i > 0) ? -stride_x : 0;
        const int64_t high_x = (i < s->nx - 1) ? stride_x : 0;

        for (int32_t j = 0; j < ny; j++) {
            const int64_t low_y = (j > 0) ? -stride_y : 0;
            const int64_t high_y = (j < ny - 1) ? stride_y : 0;

            const int64_t base = (int64_t)i * stride_x + (int64_t)j * stride_y;
            const REAL *cur = s->current + base;
            REAL *out = s->previous + base; /* the oldest level, overwritten by the newest */

            /* The transverse part of the stencil, which does not depend on k. */
            const int64_t offsets[4] = {low_x, high_x, low_y, high_y};

            /* The two z faces are peeled out so the inner loop carries no boundary test. */
            for (int32_t k = 0; k < nz; k += (nz > 1 ? nz - 1 : 1)) {
                const REAL neighbours = cur[k + offsets[0]] + cur[k + offsets[1]] +
                                        cur[k + offsets[2]] + cur[k + offsets[3]] +
                                        cur[k + ((k > 0) ? -1 : 0)] +
                                        cur[k + ((k < nz - 1) ? 1 : 0)];
                out[k] = 2 * cur[k] - out[k] + scale * (neighbours - 6 * cur[k]);
            }

            for (int32_t k = 1; k < nz - 1; k++) {
                const REAL neighbours = cur[k + offsets[0]] + cur[k + offsets[1]] +
                                        cur[k + offsets[2]] + cur[k + offsets[3]] + cur[k - 1] +
                                        cur[k + 1];
                out[k] = 2 * cur[k] - out[k] + scale * (neighbours - 6 * cur[k]);
            }
        }
    }
}

/* The exact path: the reference's arithmetic, operation for operation.
 *
 * The fast sweep above sums the six neighbours and subtracts 6 p; that is the same Laplacian
 * algebraically but about 2e-14 away from ScalarFDTD, which builds it as one flux per face, added
 * to the cell below and subtracted from the cell above, axis by axis. With walls the contract is
 * bit-identity with the reference, so the sweep and the wall pass both follow
 * neumann_laplacian, which reproduces that order exactly: per axis in x, y, z order,
 * `+= (upper - here)` if an upper neighbour exists, then `-= (here - lower)` if a lower one does.
 * With obstacles each difference is multiplied by its face's open factor first, as the reference
 * multiplies its flux (`open * d` and `d * open` are the same product, and 0 or 1 is exact). The
 * masks are bytes, cast to REAL and still multiplied: a test instead of the product would skip
 * adding a zero, whose sign can reach the result. */
static inline REAL neumann_laplacian(const acfdtd_scalar *s, const REAL *cur, int32_t i, int32_t j,
                                     int32_t k) {
    const int32_t ny = s->ny, nz = s->nz;
    const int64_t stride_x = (int64_t)ny * nz;
    const int64_t stride_y = nz;
    const REAL here = cur[0];
    REAL lap = 0;
    if (!s->has_rigid) {
        if (i < s->nx - 1) lap += cur[stride_x] - here;
        if (i > 0) lap -= here - cur[-stride_x];
        if (j < ny - 1) lap += cur[stride_y] - here;
        if (j > 0) lap -= here - cur[-stride_y];
        if (k < nz - 1) lap += cur[1] - here;
        if (k > 0) lap -= here - cur[-1];
    } else {
        /* The face above the cell along an axis shares the cell's index in that axis' face
         * array; the face below is one step back along the axis. */
        const int64_t fx = (int64_t)i * stride_x + (int64_t)j * nz + k;
        const int64_t fy = ((int64_t)i * (ny - 1) + j) * nz + k;
        const int64_t fz = ((int64_t)i * ny + j) * (nz - 1) + k;
        if (i < s->nx - 1) lap += (REAL)s->x_open[fx] * (cur[stride_x] - here);
        if (i > 0) lap -= (REAL)s->x_open[fx - stride_x] * (here - cur[-stride_x]);
        if (j < ny - 1) lap += (REAL)s->y_open[fy] * (cur[stride_y] - here);
        if (j > 0) lap -= (REAL)s->y_open[fy - nz] * (here - cur[-stride_y]);
        if (k < nz - 1) lap += (REAL)s->z_open[fz] * (cur[1] - here);
        if (k > 0) lap -= (REAL)s->z_open[fz - 1] * (here - cur[-1]);
    }
    return lap;
}

/* Cells handled at a time by exact_cells: few enough for the Laplacians to stay in the L1 cache. */
#define EXACT_BLOCK 256

/* The rigid update `(2 p - p_old) + lam^2 lap` of cells [start, end) of row (i, j), with any wall or
 * solid. It is neumann_laplacian with the loops exchanged: one plain loop per face over many cells,
 * which the compiler turns into vector code, where a cell at a time has tests in the way. Each cell
 * still sees the same operations in the same order, so the bits are the same. */
static void exact_cells(const acfdtd_scalar *s, int32_t i, int32_t j, int32_t start, int32_t end,
                        int masked) {
    const int32_t ny = s->ny, nz = s->nz;
    const int64_t stride_x = (int64_t)ny * nz;
    const int64_t row = (int64_t)i * stride_x + (int64_t)j * nz;
    const REAL scale = s->lambda_squared;
    REAL lap[EXACT_BLOCK];

    for (int32_t from = start; from < end; from += EXACT_BLOCK) {
        const int32_t n = (end - from < EXACT_BLOCK) ? end - from : EXACT_BLOCK;
        const REAL *restrict cur = s->current + row + from;
        REAL *restrict out = s->previous + row + from;
        const REAL *xu = cur + stride_x, *xl = cur - stride_x, *yu = cur + nz, *yl = cur - nz;
        /* The last cell of the row has no face above it, the first none below. */
        const int32_t zu_end = (from + n == nz) ? n - 1 : n;
        const int32_t zl_start = (from == 0) ? 1 : 0;

        for (int32_t k = 0; k < n; k++) lap[k] = 0;
        if (masked) {
            const uint8_t *ox = s->x_open + row + from;
            const uint8_t *oy = s->y_open + ((int64_t)i * (ny - 1) + j) * nz + from;
            const uint8_t *oz = s->z_open + ((int64_t)i * ny + j) * (nz - 1) + from;
            if (i < s->nx - 1)
                for (int32_t k = 0; k < n; k++) lap[k] += (REAL)ox[k] * (xu[k] - cur[k]);
            if (i > 0)
                for (int32_t k = 0; k < n; k++) lap[k] -= (REAL)ox[k - stride_x] * (cur[k] - xl[k]);
            if (j < ny - 1)
                for (int32_t k = 0; k < n; k++) lap[k] += (REAL)oy[k] * (yu[k] - cur[k]);
            if (j > 0)
                for (int32_t k = 0; k < n; k++) lap[k] -= (REAL)oy[k - nz] * (cur[k] - yl[k]);
            for (int32_t k = 0; k < zu_end; k++) lap[k] += (REAL)oz[k] * (cur[k + 1] - cur[k]);
            for (int32_t k = zl_start; k < n; k++)
                lap[k] -= (REAL)oz[k - 1] * (cur[k] - cur[k - 1]);
        } else {
            if (i < s->nx - 1)
                for (int32_t k = 0; k < n; k++) lap[k] += xu[k] - cur[k];
            if (i > 0)
                for (int32_t k = 0; k < n; k++) lap[k] -= cur[k] - xl[k];
            if (j < ny - 1)
                for (int32_t k = 0; k < n; k++) lap[k] += yu[k] - cur[k];
            if (j > 0)
                for (int32_t k = 0; k < n; k++) lap[k] -= cur[k] - yl[k];
            for (int32_t k = 0; k < zu_end; k++) lap[k] += cur[k + 1] - cur[k];
            for (int32_t k = zl_start; k < n; k++) lap[k] -= cur[k] - cur[k - 1];
        }
        for (int32_t k = 0; k < n; k++) out[k] = (2 * cur[k] - out[k]) + scale * lap[k];
    }
}

/* The same for cells of air with six open faces, where nothing needs a test: one loop. */
static void exact_air(const acfdtd_scalar *s, int32_t i, int32_t j, int32_t start, int32_t end) {
    const int64_t stride_x = (int64_t)s->ny * s->nz;
    const int64_t stride_y = s->nz;
    const REAL scale = s->lambda_squared;
    const REAL *restrict cur = s->current + (int64_t)i * stride_x + (int64_t)j * stride_y;
    REAL *restrict out = s->previous + (int64_t)i * stride_x + (int64_t)j * stride_y;
    for (int32_t k = start; k < end; k++) {
        const REAL here = cur[k];
        REAL lap = 0; /* 0 + d is not d when d is -0 */
        lap += cur[k + stride_x] - here;
        lap -= here - cur[k - stride_x];
        lap += cur[k + stride_y] - here;
        lap -= here - cur[k - stride_y];
        lap += cur[k + 1] - here;
        lap -= here - cur[k - 1];
        out[k] = (2 * here - out[k]) + scale * lap;
    }
}

/* The wall cells, after the sweep: `((2 p - (1 - a) p_old) + lam^2 lap) / (1 + a)`, in the
 * reference's order. The Laplacian is recomputed from `current` (still p^n) rather than kept from
 * the sweep: the wall is a surface, so this is cheap, and the sweep stays free of a per-cell test.
 * p_old is the copy saved before the sweep, since `previous` now holds the rigid p^{n+1}.
 * Entries [start, end) of the table: those of one plane. */
static void finish_scalar_walls(const acfdtd_scalar *s, int64_t start, int64_t end) {
    const int64_t stride_x = (int64_t)s->ny * s->nz;
    const REAL scale = s->lambda_squared;
    for (int64_t w = start; w < end; w++) {
        const int64_t index = s->wall_index[w];
        const int32_t i = (int32_t)(index / stride_x);
        const int32_t j = (int32_t)((index % stride_x) / s->nz);
        const int32_t k = (int32_t)(index % s->nz);
        const REAL a = s->wall_a[w];
        const REAL lap = neumann_laplacian(s, s->current + index, i, j, k);
        const REAL now = s->current[index], before = s->wall_scratch[w];
        /* At the start no step has solved the wall condition yet: before - now is the flow alone. */
        const REAL known = s->at_start ? (1 - a) * now - (before - now) : 2 * now - (1 - a) * before;
        s->previous[index] = (known + scale * lap) / (1 + a);
    }
}

/* The reference's last act of a step with obstacles: `p_new[rigid] = 0`. A select rather than a
 * product, so a solid cell is +0 whatever it held (a product would keep -0 or a NaN). */
static void zero_rigid_pressure(const acfdtd_scalar *s, int32_t i_start, int32_t i_end) {
    for (int64_t r = (int64_t)i_start * s->ny; r < (int64_t)i_end * s->ny; r++) {
        const int32_t *span = s->solid_span + 2 * r;
        for (int64_t c = r * s->nz + span[0]; c < r * s->nz + span[1]; c++)
            if (s->p_keep[c] == 0) s->previous[c] = 0;
    }
}

/* The same for some cells only: those written after the solids were zeroed. */
/* A cell of -1 is none. */
static void zero_if_solid(REAL *p, const uint8_t *keep, const int64_t *cells, int64_t n) {
    for (int64_t c = 0; c < n; c++)
        if (cells[c] >= 0 && keep[cells[c]] == 0) p[cells[c]] = 0;
}

/* The first entry of a wall table at or after a cell. The table is in increasing order. */
static int64_t first_entry_from(const int64_t *wall_index, int64_t n_wall, int64_t cell) {
    int64_t low = 0, high = n_wall;
    while (low < high) {
        const int64_t middle = low + (high - low) / 2;
        if (wall_index[middle] < cell)
            low = middle + 1;
        else
            high = middle;
    }
    return low;
}

/* Whether the solids can be zeroed plane by plane in the sweep: nothing but a source then writes to
 * them later in the step. */
static int zeroes_in_sweep(const acfdtd_scalar *s) {
    return s->has_rigid && !s->n_membranes;
}

/* One cell of the same update, for the two ends of a row. */
static void exact_cell(const acfdtd_scalar *s, int32_t i, int32_t j, int32_t k) {
    const int64_t index = ((int64_t)i * s->ny + j) * s->nz + k;
    const REAL *cur = s->current + index;
    const REAL lap = neumann_laplacian(s, cur, i, j, k);
    s->previous[index] = (2 * cur[0] - s->previous[index]) + s->lambda_squared * lap;
}

/* The wave update of plane i, up to the shell if there is one. Every cell gets the rigid update, as in
 * the reference's first pass; the wall pass then overwrites the wall cells, from p^{n-1} saved just
 * before. The reference does each pass on the whole room, but a plane reads only p^n from its
 * neighbours: one plane after the other gives the same bits, with one meeting of the threads per
 * step and the data still in cache.
 *
 * A row is cut where the solids touch it: masks in that span only, the plain loop in the air
 * around it. */
static void wave_plane_exact(const acfdtd_scalar *s, int32_t i) {
    const int32_t ny = s->ny, nz = s->nz;
    const int32_t k_start = s->inner[4], k_end = s->inner[5];
    const int64_t stride_x = (int64_t)ny * nz;
    const int64_t first_wall = first_entry_from(s->wall_index, s->n_wall, i * stride_x);
    int64_t wall = first_wall;
    for (; wall < s->n_wall && s->wall_index[wall] < (i + 1) * stride_x; wall++)
        s->wall_scratch[wall] = s->previous[s->wall_index[wall]];

    for (int32_t j = s->inner[2]; j < s->inner[3]; j++) {
        int32_t low = 0, high = 0;
        if (s->has_rigid) {
            const int32_t *span = s->solid_span + 2 * ((int64_t)i * ny + j);
            low = (span[0] > k_start) ? span[0] : k_start;
            high = (span[1] < k_end) ? span[1] : k_end;
        }
        if (i == 0 || i == s->nx - 1 || j == 0 || j == ny - 1 || nz < 3) {
            exact_cells(s, i, j, k_start, k_end, low < high);
            continue;
        }
        const int32_t first_air = (k_start > 0) ? k_start : 1;
        const int32_t end_air = (k_end < nz) ? k_end : nz - 1;
        if (low >= high) low = high = first_air; /* all of it is after the span */
        if (k_start == 0 && low > 0) exact_cell(s, i, j, 0);
        exact_air(s, i, j, first_air, low);
        exact_cells(s, i, j, low, high, 1);
        exact_air(s, i, j, high, end_air);
        if (k_end == nz && high < nz) exact_cell(s, i, j, nz - 1);
    }

    finish_scalar_walls(s, first_wall, wall);
}

/* The whole step of a room without a shell. */
static void scalar_sweep_exact(const acfdtd_scalar *s, int32_t i_start, int32_t i_end) {
    for (int32_t i = i_start; i < i_end; i++) {
        wave_plane_exact(s, i);
        if (zeroes_in_sweep(s)) zero_rigid_pressure(s, i, i + 1);
    }
}

/* Fold the change of velocity of each membrane into the new level, front cells then back cells, in
 * the reference's order: see ac_fdtd.scalar.ScalarFDTD._move_membranes. */
static void move_scalar_membranes(const acfdtd_scalar *s) {
    for (int64_t m = 0; m < s->n_membranes; m++)
        for (int64_t c = s->membrane_offset[m]; c < s->membrane_offset[m + 1]; c++)
            s->previous[s->membrane_index[c]] += s->membrane_value[m] / s->membrane_divisor[c];
}

/* n faces of the CPML velocity step of ac_fdtd.scalar.ScalarFDTD._apply_cpml, with the same
 * coefficients. Per face, in the reference's operation order:
 *     g = (p_upper - p_lower) * (1/dx)
 *     g = g * open, 0 on a face touching a solid, whose psi and v then stay at 0
 *     psi = b psi + a g
 *     v = v - cv (g / kappa + psi)
 * reading only p^n (`current`), so every face is independent of every other.
 *
 * Out of the layer of its own axis, kappa is 1 and a is 0: psi never leaves +0 and is not touched,
 * which saves most of the memory traffic (a slab is damped along one axis, two or three on its
 * edges). The + 0 stands for it and is not idle: it turns a g of -0 into +0, as there. */
static inline void layer_faces(REAL *restrict v, REAL *restrict psi, const REAL *restrict upper,
                               const REAL *restrict lower, const uint8_t *restrict open, int64_t n,
                               REAL inverse_dx, REAL cv, REAL kappa, REAL b, REAL a) {
    if (kappa == 1 && a == 0) {
        if (open)
            for (int64_t k = 0; k < n; k++)
                v[k] = v[k] - cv * ((upper[k] - lower[k]) * inverse_dx * (REAL)open[k] + 0);
        else
            for (int64_t k = 0; k < n; k++)
                v[k] = v[k] - cv * ((upper[k] - lower[k]) * inverse_dx + 0);
    } else {
        for (int64_t k = 0; k < n; k++) {
            REAL g = (upper[k] - lower[k]) * inverse_dx;
            if (open) g *= (REAL)open[k];
            psi[k] = b * psi[k] + a * g;
            v[k] = v[k] - cv * (g / kappa + psi[k]);
        }
    }
}

/* The same along z, where the coefficients change from face to face: arrays from the first face. */
static inline void layer_faces_z(REAL *restrict v, REAL *restrict psi, const REAL *restrict upper,
                                 const REAL *restrict lower, const uint8_t *restrict open,
                                 int64_t n, REAL inverse_dx, REAL cv, const REAL *restrict kappa,
                                 const REAL *restrict b, const REAL *restrict a) {
    for (int64_t k = 0; k < n; k++) {
        REAL g = (upper[k] - lower[k]) * inverse_dx;
        if (open) g *= (REAL)open[k];
        psi[k] = b[k] * psi[k] + a[k] * g;
        v[k] = v[k] - cv * (g / kappa[k] + psi[k]);
    }
}

static inline int64_t clamped(int64_t value, int64_t low, int64_t high) {
    return (value < low) ? low : (value > high) ? high : value;
}

/* The faces of row cj of plane r of a box: the x faces below the row's cells, then their y faces and
 * their z faces. The last plane has x faces only, the last row y faces only. The masks are read only
 * if the solids touch the row of cells above the faces (solid_span): they are all 1 otherwise. */
static void layer_velocity_row(const acfdtd_scalar *s, const int64_t *region, int64_t r,
                               int64_t cj) {
    const int64_t nx = s->nx, ny = s->ny, nz = s->nz, stride_x = ny * nz;
    const int64_t i = region[CPML3_I0] + r, j = region[CPML3_J0] + cj, k0 = region[CPML3_K0];
    const int64_t ni = region[CPML3_I1] - region[CPML3_I0];
    const int64_t nj = region[CPML3_J1] - region[CPML3_J0], nk = region[CPML3_K1] - k0;
    const REAL inverse_dx = s->inverse_dx, cv = s->cpml_cv;
    const REAL *here = s->current + i * stride_x + j * nz + k0;

    int masked = 0;
    if (s->has_rigid && i < nx && j < ny) {
        const int32_t *span = s->solid_span + 2 * (i * ny + j);
        masked = span[0] < span[1];
    }

    if (cj < nj && i > 0 && i < nx) { /* between cells i - 1 and i */
        const int64_t f = region[CPML3_XFACES] + (r * nj + cj) * nk;
        layer_faces(s->vx + f, s->psi_vx + f, here, here - stride_x,
                    masked ? s->x_open + (i - 1) * stride_x + j * nz + k0 : NULL, nk, inverse_dx, cv,
                    s->kx_v[i], s->bx_v[i], s->ax_v[i]);
    }
    if (r < ni && j > 0 && j < ny) { /* between cells j - 1 and j */
        const int64_t f = region[CPML3_YFACES] + (r * (nj + 1) + cj) * nk;
        layer_faces(s->vy + f, s->psi_vy + f, here, here - nz,
                    masked ? s->y_open + (i * (ny - 1) + j - 1) * nz + k0 : NULL, nk, inverse_dx, cv,
                    s->ky_v[j], s->by_v[j], s->ay_v[j]);
    }
    if (r < ni && cj < nj) { /* between cells k - 1 and k: damped, plain, damped */
        const int64_t start = (k0 > 0) ? k0 : 1;
        const int64_t end = (k0 + nk < nz) ? k0 + nk + 1 : nz;
        const int64_t plain = clamped(s->z_plain_v[0], start, end);
        const int64_t damped = clamped(s->z_plain_v[1], plain, end);
        const REAL *cur = s->current + i * stride_x + j * nz;
        /* Shifted so that face k is at index k. */
        const int64_t f = region[CPML3_ZFACES] + (r * nj + cj) * (nk + 1) - k0;
        const uint8_t *open = masked ? s->z_open + (i * ny + j) * (nz - 1) : NULL;
        const int64_t cuts[4] = {start, plain, damped, end};
        for (int part = 0; part < 3; part++) {
            const int64_t k = cuts[part], n = cuts[part + 1] - k;
            if (n <= 0) continue;
            const uint8_t *open_k = open ? open + k - 1 : NULL;
            if (part == 1)
                layer_faces(s->vz + f + k, s->psi_vz + f + k, cur + k, cur + k - 1, open_k, n,
                            inverse_dx, cv, 1, 1, 0);
            else
                layer_faces_z(s->vz + f + k, s->psi_vz + f + k, cur + k, cur + k - 1, open_k, n,
                              inverse_dx, cv, s->kz_v + k, s->bz_v + k, s->az_v + k);
        }
    }
}

/* One axis of the CPML pressure step on n cells, added to `sum`:
 *     d = (v_upper - v_lower) * (1/dx),   psi = b psi + a d,   sum += d / kappa + psi
 * with the same short cut as layer_faces where the axis is not damped. */
static inline void layer_divergence(REAL *restrict sum, REAL *restrict psi,
                                    const REAL *restrict upper, const REAL *restrict lower,
                                    int64_t n, REAL inverse_dx, REAL kappa, REAL b, REAL a) {
    if (kappa == 1 && a == 0) {
        for (int64_t k = 0; k < n; k++) sum[k] += (upper[k] - lower[k]) * inverse_dx + 0;
    } else {
        for (int64_t k = 0; k < n; k++) {
            const REAL divergence = (upper[k] - lower[k]) * inverse_dx;
            psi[k] = b * psi[k] + a * divergence;
            sum[k] += divergence / kappa + psi[k];
        }
    }
}

static inline void layer_divergence_z(REAL *restrict sum, REAL *restrict psi,
                                      const REAL *restrict upper, const REAL *restrict lower,
                                      int64_t n, REAL inverse_dx, const REAL *restrict kappa,
                                      const REAL *restrict b, const REAL *restrict a) {
    for (int64_t k = 0; k < n; k++) {
        const REAL divergence = (upper[k] - lower[k]) * inverse_dx;
        psi[k] = b[k] * psi[k] + a[k] * divergence;
        sum[k] += divergence / kappa[k] + psi[k];
    }
}

/* The CPML pressure step on a row of cells, writing p^{n+1} (`previous`) on the shell:
 *     p^{n+1} = p^n - cp (((d_x / kappa_x + psi_px) + (d_y / kappa_y + psi_py))
 *                          + (d_z / kappa_z + psi_pz))
 * The sum is grouped as the reference accumulates it: a zeroed array with each axis' whole term
 * added in turn, so it starts from 0 here too (0 + t is t except for the sign of a zero). Reads
 * only this box's faces, written by the previous sweep. */
static void layer_pressure_row(const acfdtd_scalar *s, const int64_t *region, int64_t r,
                               int64_t cj) {
    const int64_t ny = s->ny, nz = s->nz;
    const int64_t i = region[CPML3_I0] + r, j = region[CPML3_J0] + cj;
    const int64_t nj = region[CPML3_J1] - region[CPML3_J0];
    const int64_t k0 = region[CPML3_K0], k1 = region[CPML3_K1], nk = k1 - k0;
    const REAL inverse_dx = s->inverse_dx, cp = s->cpml_cp;

    /* All shifted so that cell k, and the face below it, are at index k. */
    const int64_t cells = region[CPML3_CELLS] + (r * nj + cj) * nk - k0;
    const REAL *vx = s->vx + region[CPML3_XFACES] + (r * nj + cj) * nk - k0;
    const REAL *vy = s->vy + region[CPML3_YFACES] + (r * (nj + 1) + cj) * nk - k0;
    const REAL *vz = s->vz + region[CPML3_ZFACES] + (r * nj + cj) * (nk + 1) - k0;
    REAL *psi_z = s->psi_pz + cells;
    const REAL *restrict cur = s->current + (i * ny + j) * nz;
    REAL *restrict out = s->previous + (i * ny + j) * nz;
    REAL sum[EXACT_BLOCK];

    for (int64_t from = k0; from < k1; from += EXACT_BLOCK) {
        const int64_t to = (k1 - from < EXACT_BLOCK) ? k1 : from + EXACT_BLOCK, n = to - from;
        for (int64_t k = 0; k < n; k++) sum[k] = 0;
        layer_divergence(sum, s->psi_px + cells + from, vx + nj * nk + from, vx + from, n,
                         inverse_dx, s->kx_p[i], s->bx_p[i], s->ax_p[i]);
        layer_divergence(sum, s->psi_py + cells + from, vy + nk + from, vy + from, n, inverse_dx,
                         s->ky_p[j], s->by_p[j], s->ay_p[j]);
        const int64_t plain = clamped(s->z_plain_p[0], from, to);
        const int64_t damped = clamped(s->z_plain_p[1], plain, to);
        layer_divergence_z(sum, psi_z + from, vz + from + 1, vz + from, plain - from, inverse_dx,
                           s->kz_p + from, s->bz_p + from, s->az_p + from);
        layer_divergence(sum + (plain - from), psi_z + plain, vz + plain + 1, vz + plain,
                         damped - plain, inverse_dx, 1, 1, 0);
        layer_divergence_z(sum + (damped - from), psi_z + damped, vz + damped + 1, vz + damped,
                           to - damped, inverse_dx, s->kz_p + damped, s->bz_p + damped,
                           s->az_p + damped);
        for (int64_t k = 0; k < n; k++) out[from + k] = cur[from + k] - cp * sum[k];
    }
}

/* The faces of the shell at the bottom of cell plane i (x) and inside it (y, z). */
static void layer_velocity_plane(const acfdtd_scalar *s, int32_t i) {
    for (int64_t b = 0; b < s->n_cpml_regions; b++) {
        const int64_t *region = s->cpml_region + b * CPML3_COLUMNS;
        /* Up to i1 included: the x faces on the far side of the box. */
        if (i < region[CPML3_I0] || i > region[CPML3_I1]) continue;
        for (int64_t cj = 0; cj <= region[CPML3_J1] - region[CPML3_J0]; cj++)
            layer_velocity_row(s, region, i - region[CPML3_I0], cj);
    }
}

/* The last pass on plane i of an open room: the cells of its shell, then its solids. */
static void finish_open_plane(const acfdtd_scalar *s, int32_t i) {
    for (int64_t b = 0; b < s->n_cpml_regions; b++) {
        const int64_t *region = s->cpml_region + b * CPML3_COLUMNS;
        if (i < region[CPML3_I0] || i >= region[CPML3_I1]) continue;
        for (int64_t cj = 0; cj < region[CPML3_J1] - region[CPML3_J0]; cj++)
            layer_pressure_row(s, region, i - region[CPML3_I0], cj);
    }
    if (zeroes_in_sweep(s)) zero_rigid_pressure(s, i, i + 1);
}

/* The time a cell of the shell takes, in cells of the wave update (measured roughly:
 * the speed is the same from 2 to 6). */
#define LAYER_CELL_COST 3

/* The first plane of part `part` of `parts` in an open room, for parts of equal cost. In parts of
 * equal height, the first and last threads would get the planes that are all shell, and the others
 * would wait for them. */
static int32_t open_part_start(const acfdtd_scalar *s, int32_t part, int32_t parts) {
    const int64_t plane = (int64_t)s->ny * s->nz;
    const int64_t inside = (int64_t)(s->inner[3] - s->inner[2]) * (s->inner[5] - s->inner[4]);
    const int64_t shell_cost = LAYER_CELL_COST * plane;
    const int64_t inner_cost = inside + LAYER_CELL_COST * (plane - inside);
    const int64_t n_inner = s->inner[1] - s->inner[0];
    const int64_t total = n_inner * inner_cost + (s->nx - n_inner) * shell_cost;
    int64_t before = 0;
    int32_t i = 0;
    for (; i < s->nx; i++) {
        const int64_t cost = (i >= s->inner[0] && i < s->inner[1]) ? inner_cost : shell_cost;
        if ((before + cost / 2) * parts >= total * part) break; /* the nearest border */
        before += cost;
    }
    return i;
}

/* The step of an open room, planes [start, end): all that is done on a plane follows closely, while
 * its pressure is in cache. The cells of a plane wait for the x faces above them, so they are
 * finished one plane behind; the last plane of a part waits for the next part (open_borders). */
static void open_planes(const acfdtd_scalar *s, int32_t start, int32_t end) {
    for (int32_t i = start; i < end; i++) {
        if (i >= s->inner[0] && i < s->inner[1]) wave_plane_exact(s, i);
        layer_velocity_plane(s, i);
        if (i > start) finish_open_plane(s, i - 1);
    }
    if (end == s->nx && end > start) finish_open_plane(s, end - 1); /* a wall: no face above */
}

/* ------------------------------------------------------------------- the thread pool --- */

/* One pool, shared by every kernel. A sweep is a function plus the range of planes to run it
 * over, so adding a kernel does not mean adding a thread pool or a case to a switch. */
typedef void (*sweep_function)(const void *state, int32_t i_start, int32_t i_end);

#ifdef __wasm__
static const int n_threads = 1;
#else
/* A thread that has nothing to do looks for work this many times before it sleeps (some tens of
 * microseconds). Waking a sleeping thread costs more than a whole step of a small grid, and the next
 * sweep is nearly always asked for within a few microseconds. Past that it sleeps, so an idle pool
 * costs nothing and a busy machine gets its processors back. */
#define SPINS 2000

static inline void spin_pause(void) {
#if defined(__aarch64__)
    __asm__ __volatile__("isb");
#elif defined(__x86_64__) || defined(__i386__)
    __asm__ __volatile__("pause");
#endif
}

/* What the calling thread and one helper share. A helper reads the sweep below only once its own
 * ticket has moved, and the sweep is not touched again before all those called have finished: so a
 * sweep can call some of the helpers only, and the others need not know. */
typedef struct {
    _Alignas(128) atomic_uint ticket; /* counts the sweeps this helper was called for */
    atomic_int asleep;
    pthread_cond_t called;
} helper;

static pthread_mutex_t pool_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t work_done = PTHREAD_COND_INITIALIZER;
static pthread_t workers[MAX_THREADS];
static helper helpers[MAX_THREADS];

/* One run at a time: there is one pool, and two Python threads may each run a solver (ctypes lets go
 * of the interpreter's lock). Held by every function that uses the pool or changes it. */
static pthread_mutex_t run_lock = PTHREAD_MUTEX_INITIALIZER;
static atomic_int n_threads;   /* workers including the calling thread; 0 before the first use */
static atomic_int outstanding; /* helper threads still working on this sweep */
static atomic_int caller_asleep;
static const void *shared_state = NULL;
static sweep_function shared_sweep = NULL; /* NULL: the helper ends */
static int32_t shared_extent = 0;
static int shared_team = 1; /* threads on this sweep, the calling one included */
#endif

static void velocity_sweep(const void *state, int32_t start, int32_t end) {
    update_velocity((const acfdtd *)state, start, end);
}

static void pressure_sweep(const void *state, int32_t start, int32_t end) {
    update_pressure((const acfdtd *)state, start, end);
}

static void damping_sweep(const void *state, int32_t start, int32_t end) {
    damp_pressure((const acfdtd *)state, start, end);
}

static void zero_solid_sweep(const void *state, int32_t start, int32_t end) {
    zero_solid_pressure((const acfdtd *)state, start, end);
}

static void wave_sweep(const void *state, int32_t start, int32_t end) {
    scalar_sweep((const acfdtd_scalar *)state, start, end);
}

static void exact_wave_sweep(const void *state, int32_t start, int32_t end) {
    scalar_sweep_exact((const acfdtd_scalar *)state, start, end);
}

static void zero_rigid_sweep(const void *state, int32_t start, int32_t end) {
    zero_rigid_pressure((const acfdtd_scalar *)state, start, end);
}

/* Dispatched with one unit per thread: the parts of an open room are not of equal height. */
static void open_sweep(const void *state, int32_t start, int32_t end) {
    const acfdtd_scalar *s = (const acfdtd_scalar *)state;
    for (int32_t part = start; part < end; part++)
        open_planes(s, open_part_start(s, part, n_threads), open_part_start(s, part + 1, n_threads));
}

/* The last plane of each part, once every part has its faces. */
static void open_borders_sweep(const void *state, int32_t start, int32_t end) {
    const acfdtd_scalar *s = (const acfdtd_scalar *)state;
    for (int32_t part = start; part < end; part++) {
        const int32_t first = open_part_start(s, part, n_threads);
        const int32_t last = open_part_start(s, part + 1, n_threads);
        if (last > first && last < s->nx) finish_open_plane(s, last - 1);
    }
}

/* An equal share of the slowest axis each, so every thread owns one contiguous block of
 * memory. Dynamic block-stealing was tried here and measured no better: the kernel saturates
 * the memory system somewhere around eight threads, so what limits a sweep is bandwidth rather
 * than one thread finishing late. The simpler split stays. */
static void run_chunk(const void *state, sweep_function sweep, int32_t extent, int index, int team) {
    const int32_t start = (int32_t)((int64_t)extent * index / team);
    const int32_t end = (int32_t)((int64_t)extent * (index + 1) / team);
    if (start < end) sweep(state, start, end);
}

#ifdef __wasm__
static void begin_run(void) {}
static void end_run(void) {}

int acfdtd_set_threads(int requested) {
    (void)requested;
    return n_threads;
}

int acfdtd_thread_count(void) { return n_threads; }

static void dispatch_team(const void *state, sweep_function sweep, int32_t extent, int team) {
    run_chunk(state, sweep, extent, 0, team);
}
#else
/* Both waits below follow one rule, which is what makes them safe: the side that waits says it is
 * asleep and then looks once more, the side that wakes changes the value and then looks whether the
 * other sleeps. These are sequentially consistent, so at least one of them sees the other. */
static void wait_for_ticket(helper *self, unsigned seen) {
    for (int spin = 0; spin < SPINS; spin++) {
        if (atomic_load_explicit(&self->ticket, memory_order_acquire) != seen) return;
        spin_pause();
    }
    pthread_mutex_lock(&pool_lock);
    atomic_store(&self->asleep, 1);
    while (atomic_load(&self->ticket) == seen) pthread_cond_wait(&self->called, &pool_lock);
    atomic_store(&self->asleep, 0);
    pthread_mutex_unlock(&pool_lock);
}

static void wait_for_helpers(void) {
    for (int spin = 0; spin < SPINS; spin++) {
        if (atomic_load_explicit(&outstanding, memory_order_acquire) == 0) return;
        spin_pause();
    }
    pthread_mutex_lock(&pool_lock);
    atomic_store(&caller_asleep, 1);
    while (atomic_load(&outstanding) > 0) pthread_cond_wait(&work_done, &pool_lock);
    atomic_store(&caller_asleep, 0);
    pthread_mutex_unlock(&pool_lock);
}

static void call_helper(helper *other) {
    atomic_fetch_add(&other->ticket, 1);
    if (atomic_load(&other->asleep)) {
        pthread_mutex_lock(&pool_lock);
        pthread_cond_signal(&other->called);
        pthread_mutex_unlock(&pool_lock);
    }
}

static void *worker_main(void *argument) {
    const int index = (int)(intptr_t)argument;
    helper *self = &helpers[index];

    /* Starts at zero, and the ticket is reset to zero before the thread is made. Reading the current
     * ticket here instead would lose a sweep asked for while the thread was starting up, and the
     * calling thread would wait for it forever. */
    unsigned seen = 0;

    for (;;) {
        wait_for_ticket(self, seen);
        seen++; /* one sweep at a time: the next waits for this one */
        if (shared_sweep == NULL) return NULL;
        run_chunk(shared_state, shared_sweep, shared_extent, index, shared_team);

        if (atomic_fetch_sub(&outstanding, 1) == 1 && atomic_load(&caller_asleep)) {
            pthread_mutex_lock(&pool_lock);
            pthread_cond_signal(&work_done);
            pthread_mutex_unlock(&pool_lock);
        }
    }
}

static void stop_pool(void) {
    shared_sweep = NULL;
    shared_state = NULL;
    for (int index = 1; index < n_threads; index++) call_helper(&helpers[index]);
    for (int index = 1; index < n_threads; index++) {
        pthread_join(workers[index], NULL);
        pthread_cond_destroy(&helpers[index].called);
    }
    n_threads = 0;
}

/* How many threads to use when the caller does not say.
 *
 * Not simply every logical processor. On a machine with both performance and efficiency cores
 * -- which is every recent Apple one -- the measured throughput on all twenty-four logical
 * processors was below what sixteen performance cores alone reached, because the sweep ends
 * when its slowest share does. Where the OS distinguishes the two kinds, use the fast ones;
 * everywhere else this falls through to the processor count and behaves as expected. */
static int default_threads(void) {
#ifdef __APPLE__
    int fast = 0;
    size_t size = sizeof(fast);
    if (sysctlbyname("hw.perflevel0.logicalcpu", &fast, &size, NULL, 0) == 0 && fast > 0)
        return fast;
#endif
    const long online = sysconf(_SC_NPROCESSORS_ONLN);
    return online > 0 ? (int)online : 1;
}

/* A child made by fork() has the memory of its parent but none of its helpers, and maybe a lock that
 * nobody will release. It starts again without a pool. */
static void forget_pool(void) {
    pthread_mutex_init(&run_lock, NULL);
    pthread_mutex_init(&pool_lock, NULL);
    pthread_cond_init(&work_done, NULL);
    atomic_store(&caller_asleep, 0);
    n_threads = 0;
}

static void watch_forks(void) { pthread_atfork(NULL, NULL, forget_pool); }

static int make_pool(int requested) {
    static pthread_once_t watched = PTHREAD_ONCE_INIT;
    pthread_once(&watched, watch_forks);

    if (requested <= 0) requested = default_threads();
    if (requested > MAX_THREADS) requested = MAX_THREADS;
    if (requested == n_threads) return n_threads;

    stop_pool();
    int made = 1;
    for (; made < requested; made++) {
        helper *other = &helpers[made];
        atomic_store(&other->ticket, 0);
        atomic_store(&other->asleep, 0);
        pthread_cond_init(&other->called, NULL);
        /* Refused where the number of processes is limited: make do with those there are. */
        if (pthread_create(&workers[made], NULL, worker_main, (void *)(intptr_t)made) != 0) {
            pthread_cond_destroy(&other->called);
            break;
        }
    }
    n_threads = made;
    return made;
}

static void begin_run(void) {
    pthread_mutex_lock(&run_lock);
    if (n_threads == 0) make_pool(0);
}

static void end_run(void) { pthread_mutex_unlock(&run_lock); }

/* Set the thread count; 0 asks for the default above. Returns what was set. Waits for a run that
 * another thread has started. */
int acfdtd_set_threads(int requested) {
    pthread_mutex_lock(&run_lock);
    const int made = make_pool(requested);
    pthread_mutex_unlock(&run_lock);
    return made;
}

/* Does not wait for a run: there is a pool then, and its size is known. */
int acfdtd_thread_count(void) {
    const int known = n_threads;
    if (known > 0) return known;
    begin_run();
    const int made = n_threads;
    end_run();
    return made;
}

/* Run a sweep over [0, extent) on `team` threads, at most n_threads. The calling thread takes chunk 0
 * itself rather than waiting: one fewer context switch per sweep, and it keeps the serial case free of
 * any pool machinery at all. */
static void dispatch_team(const void *state, sweep_function sweep, int32_t extent, int team) {
    if (team > 1) {
        shared_state = state;
        shared_sweep = sweep;
        shared_extent = extent;
        shared_team = team;
        atomic_store(&outstanding, team - 1);
        for (int index = 1; index < team; index++) call_helper(&helpers[index]);
    }
    run_chunk(state, sweep, extent, 0, team);
    if (team > 1) wait_for_helpers();
}
#endif

static void dispatch(const void *state, sweep_function sweep, int32_t extent) {
    dispatch_team(state, sweep, extent, n_threads);
}

/* ------------------------------------------------------------------------ the loops ---- */

static void gather_walls(const acfdtd *s) {
    for (int64_t w = 0; w < s->n_wall; w++) s->wall_scratch[w] = s->p[s->wall_index[w]];
}

/* The closed-form solve of the time-centred wall condition, on boundary cells only. */
static void finish_walls(const acfdtd *s) {
    for (int64_t w = 0; w < s->n_wall; w++) {
        const int64_t index = s->wall_index[w];
        s->p[index] = s->p[index] * s->wall_from_updated[w] -
                      s->wall_scratch[w] * s->wall_from_previous[w];
    }
}

/* After the solids, whose faces these are, and before the pressure update reads them. */
static void move_membranes(const acfdtd *s) {
    REAL *const velocity[3] = {s->vx, s->vy, s->vz};
    for (int64_t m = 0; m < s->n_membranes; m++) {
        REAL *v = velocity[s->membrane_axis[m]];
        for (int64_t f = s->membrane_offset[m]; f < s->membrane_offset[m + 1]; f++)
            v[s->membrane_index[f]] = s->membrane_value[m];
    }
}

/* Steps [first, last) of a chunk of n_steps, which is also the row length of the recording. Without
 * a membrane the caller asks for the whole chunk at once. */
void acfdtd_run(acfdtd *s, int64_t step_offset, int64_t first, int64_t last) {
    begin_run();

    for (int64_t step = first; step < last; step++) {
        const int64_t absolute = step_offset + step;

        dispatch(s, velocity_sweep, s->nx);
        move_membranes(s);

        if (s->n_wall) gather_walls(s);
        dispatch(s, pressure_sweep, s->nx);
        if (s->n_wall) finish_walls(s);
        if (s->has_layer) dispatch(s, damping_sweep, s->nx);

        for (int64_t source = 0; source < s->n_sources; source++)
            if (absolute < s->source_length)
                s->p[s->source_index[source]] +=
                    s->src_coef * s->source_signal[source * s->source_length + absolute];

        /* A source in a solid, or the cells between the two sides of a thick membrane. */
        if (s->has_rigid) dispatch(s, zero_solid_sweep, s->nx);

        for (int64_t receiver = 0; receiver < s->n_receivers; receiver++)
            s->recording[receiver * s->n_steps + step] = s->p[s->receiver_index[receiver]];
    }
    end_run();
}

/* Soft sources after the wall solve, so a source on a wall cell is not divided by 1 + a. A
 * zero increment is skipped, as the reference skips it. */
static void inject_sources(const acfdtd_scalar *s, int64_t absolute) {
    for (int64_t src = 0; src < s->n_sources; src++) {
        if (absolute >= s->source_length[src]) continue;
        const REAL delta = s->source_pool[s->source_offset[src] + absolute];
        if (delta != 0) s->previous[s->source_index[src]] += s->src_coef * delta;
    }
}

/* Steps [first, last) of a chunk, as above. Leaves the newest level in `current`, having swapped the
 * two pointers once per step. The caller tracks which of its two arrays that is by counting steps. */
void acfdtd_scalar_run(acfdtd_scalar *s, int64_t first, int64_t last) {
    begin_run();

    for (int64_t step = first; step < last; step++) {
        const int64_t absolute = s->step_offset + step;
        s->at_start = absolute == 0;

        /* Velocity probes read p^n, before the update replaces anything. */
        for (int64_t r = 0; r < s->n_velocity; r++) {
            const int64_t lower = s->velocity_lower[r];
            REAL value = 0;
            if (s->velocity_stored[r])
                value = *s->velocity_stored[r];
            else if (lower >= 0)
                value = s->current[s->velocity_cell[r]] - s->current[lower];
            s->velocity_difference[r * s->n_steps + step] = value;
        }

        /* The faces of the shell are written before the cells that read them, and its cells are the
         * shell's alone (the wave update stops at `inner`, no wall or membrane is in there): the
         * reference's order gives the same bits. */
        if (s->n_cpml_regions) {
            dispatch(s, open_sweep, n_threads);
            if (n_threads > 1) dispatch(s, open_borders_sweep, n_threads);
        } else if (s->n_wall || s->has_rigid) {
            dispatch(s, exact_wave_sweep, s->nx);
        } else {
            dispatch(s, wave_sweep, s->nx);
        }

        move_scalar_membranes(s);

        inject_sources(s, absolute);

        /* Last, after walls and sources: a source in a solid cell is undone here, as there. */
        if (zeroes_in_sweep(s)) {
            zero_if_solid(s->previous, s->p_keep, s->source_index, s->n_sources);
        } else if (s->has_rigid) {
            dispatch(s, zero_rigid_sweep, s->nx);
        }

        REAL *swap = s->current;
        s->current = s->previous;
        s->previous = swap;

        for (int64_t r = 0; r < s->n_receivers; r++)
            s->recording[r * s->n_steps + step] = s->current[s->receiver_index[r]];
    }
    end_run();
}

/* ============================================================= the 2D kernel ============ */

/* The plane counterpart of the pressure-velocity kernel above: two velocity components instead
 * of three, the inner (contiguous) axis is y, and the cell measure is an area. The derivation,
 * the stored-state pairing (p^n, v^{n-1/2}), and the wall / layer / relaxation treatment are all
 * identical to the 3D kernel and to ac_fdtd.scheme2d; only the indexing loses an axis. The struct
 * is mirrored field for field by a ctypes Structure, and acfdtd2d_struct_size lets a test check
 * that the two still agree. It shares the one thread pool. */

/* One step of a plane in one sweep. What is done on a row is in two halves: `begin` reads the old
 * pressure of the row and of its neighbours, `finish` needs what `begin` wrote for the row and for the
 * next one. So row i - 1 is finished right after row i has begun, while both are in cache, and no row
 * is finished before its neighbours have read it.
 *
 * Each thread takes the rows [starts[t], starts[t + 1]). The last row of a part waits for the first
 * one of the next part: the calling thread finishes these few rows once all have met. */
typedef void (*row_function)(const void *state, int32_t i);

typedef struct {
    const void *state;
    row_function begin, finish;
    int team;
    int32_t starts[MAX_THREADS + 1];
} row_plan;

/* How many threads a plane deserves. With n threads a step takes its work over n, plus a time per
 * thread to call it and wait for it: the best n grows like the square root of the work. Measured on an
 * M2 Ultra: 2 threads for 100 x 100 cells, 5 for 300 x 300, 8 for 500 x 500. All of them on a small
 * plane is slower than one alone. */
#define CELLS_FOR_ONE_THREAD 3600

static int team_for(int64_t cells) {
    int team = 1;
    while (team < n_threads && (int64_t)(team + 1) * (team + 1) * CELLS_FOR_ONE_THREAD <= cells) team++;
    return team;
}

/* Dispatched with one unit per thread. */
static void row_sweep(const void *state, int32_t start, int32_t end) {
    const row_plan *plan = (const row_plan *)state;
    for (int32_t part = start; part < end; part++) {
        const int32_t first = plan->starts[part], last = plan->starts[part + 1];
        for (int32_t i = first; i < last; i++) {
            plan->begin(plan->state, i);
            if (i > first) plan->finish(plan->state, i - 1);
        }
    }
}

static void run_rows(const row_plan *plan) {
    dispatch_team(plan, row_sweep, plan->team, plan->team);
    for (int part = 0; part < plan->team; part++)
        if (plan->starts[part + 1] > plan->starts[part])
            plan->finish(plan->state, plan->starts[part + 1] - 1);
}

typedef struct {
    int32_t nx, ny;
    int32_t n_relax;
    int64_t n_wall;
    int64_t n_sources;
    int64_t n_receivers;
    int64_t n_steps;
    int64_t source_length;

    REAL vel_coef;
    REAL pres_coef;
    REAL src_coef;
    REAL relax_scale;

    REAL *p;
    REAL *vx;
    REAL *vy;
    REAL *psi; /* n_relax planes of nx*ny */

    REAL relax_decay[MAX_RELAXATION];
    REAL relax_mean[MAX_RELAXATION];
    REAL relax_gain[MAX_RELAXATION];

    const REAL *cell[2];
    const REAL *face[2];
    int32_t has_layer;

    const int64_t *wall_index;
    const REAL *wall_from_updated;
    const REAL *wall_from_previous;
    REAL *wall_scratch;

    const int64_t *source_index;
    const REAL *source_signal;

    const int64_t *receiver_index;
    REAL *recording;

    /* Rigid interior obstacles. A velocity face touching a solid cell is held at zero every step
     * (v.n = 0, the same condition that makes the domain's own walls rigid), and a solid cell's
     * pressure is held at zero. The two masks carry that as 0/1 factors so the sweeps stay
     * branchless: `vx_open`/`vy_open` are the open-face factors on the two velocity grids, and
     * `p_keep` is zero on solid cells. All absent when `has_rigid` is 0, which costs nothing. */
    const uint8_t *vx_open; /* (nx+1)*ny: 0 on x-faces touching a solid, else 1 */
    const uint8_t *vy_open; /* nx*(ny+1): 0 on y-faces touching a solid, else 1 */
    const uint8_t *p_keep;  /* nx*ny: 0 on solid cells, else 1 */
    int32_t has_rigid;
    const int32_t *solid_span; /* as in acfdtd_scalar, per row: the masks are 1 outside it */

    /* Prescribed (hard) sources — the counterpart of add_prescribed_source in the reference scheme,
     * the building block of a shaped velocity/pressure source. Each one overwrites a node inside its
     * window [start, start + length): a pressure source sets p; a velocity source sets vx or vy
     * (its axis). Indices are flat offsets into the matching array. The signals are rows of
     * pres_length. Timing matches the reference: velocity before the pressure update reads it,
     * pressure as the last write before the rigid-cell clamp. The velocity ones are sorted by row
     * i, those of row i being [pv_row[i], pv_row[i + 1]), in insertion order within a row. */
    int64_t n_pres_pressure;
    int64_t n_pres_velocity;
    int64_t pres_length;
    const int64_t *pp_index;
    const int64_t *pp_start;
    const int64_t *pp_length;
    const REAL *pp_signal; /* n_pres_pressure rows of pres_length */
    const int32_t *pv_axis;
    const int64_t *pv_index;
    const int64_t *pv_start;
    const int64_t *pv_length;
    const REAL *pv_signal; /* n_pres_velocity rows of pres_length */
    const int64_t *pv_row;

    int64_t absolute; /* the step being done, on the clock of the signals; set by acfdtd2d_run */
} acfdtd2d;

size_t acfdtd2d_struct_size(void) { return sizeof(acfdtd2d); }

/* The prescribed velocity faces of row i: after the velocity update, before the pressure update
 * reads them (a driven piston). */
static void drive_velocity_row_2d(const acfdtd2d *s, int32_t i) {
    for (int64_t k = s->pv_row[i]; k < s->pv_row[i + 1]; k++) {
        const int64_t offset = s->absolute - s->pv_start[k];
        if (offset >= 0 && offset < s->pv_length[k]) {
            REAL *v = (s->pv_axis[k] == 0) ? s->vx : s->vy;
            v[s->pv_index[k]] = s->pv_signal[k * s->pres_length + offset];
        }
    }
}

/* The velocity of row i: vx on the faces below its cells on the outer axis, vy on the inner one. The
 * loop bounds hold the four wall faces at zero without a test. Layer damping is folded in; without a
 * layer its factors are all 1. A face against a solid is then held at zero (v.n = 0), in the span of
 * the row that the solids touch. */
static void velocity_row_2d(const void *state, int32_t i) {
    const acfdtd2d *s = (const acfdtd2d *)state;
    const int64_t ny = s->ny;
    const REAL c = s->vel_coef;
    const REAL *restrict p = s->p + i * ny;
    REAL *restrict vy = s->vy + i * (ny + 1);
    REAL *restrict vx = s->vx + i * ny;

    if (s->has_layer) {
        const REAL fx = s->cell[0][i], gx = s->face[0][i];
        const REAL *restrict face = s->face[1], *restrict cell = s->cell[1];
        for (int64_t j = 1; j < ny; j++) vy[j] = (vy[j] - c * (p[j] - p[j - 1])) * (fx * face[j]);
        if (i > 0)
            for (int64_t j = 0; j < ny; j++) vx[j] = (vx[j] - c * (p[j] - p[j - ny])) * (gx * cell[j]);
        /* The wall faces are at 0, unless a source has left one moving: the layer damps it. */
        vy[0] *= fx * face[0];
        vy[ny] *= fx * face[ny];
        if (i == 0)
            for (int64_t j = 0; j < ny; j++) vx[j] *= gx * cell[j];
    } else {
        for (int64_t j = 1; j < ny; j++) vy[j] = vy[j] - c * (p[j] - p[j - 1]);
        if (i > 0)
            for (int64_t j = 0; j < ny; j++) vx[j] = vx[j] - c * (p[j] - p[j - ny]);
    }

    if (s->n_pres_velocity) drive_velocity_row_2d(s, i);
    if (s->has_rigid) {
        const int64_t low = s->solid_span[2 * i], high = s->solid_span[2 * i + 1];
        const uint8_t *restrict y_open = s->vy_open + i * (ny + 1);
        const uint8_t *restrict x_open = s->vx_open + i * ny;
        for (int64_t j = low; j < high; j++) vy[j] *= (REAL)y_open[j];
        for (int64_t j = low; j < high; j++) vx[j] *= (REAL)x_open[j];
    }
}

/* The far wall across the outer axis, which is above the last row and below none: before the rows, for
 * the last one reads it. */
static void drive_far_wall_2d(const acfdtd2d *s) {
    if (!s->n_pres_velocity) return;
    if (s->has_layer) {
        REAL *restrict vx = s->vx + (int64_t)s->nx * s->ny;
        const REAL gx = s->face[0][s->nx];
        for (int64_t j = 0; j < s->ny; j++) vx[j] *= gx * s->cell[1][j];
    }
    drive_velocity_row_2d(s, s->nx);
}

/* n cells of the pressure update, with the relaxation states: one plain loop per state, over few
 * enough cells for the divergence to stay in the L1 cache. Each cell sees
 *     added = scale d + sum over the states of mean (state - gain d),   p += added - coef d. */
static void advance_pressure_2d(const acfdtd2d *s, int64_t first, int64_t n, const REAL *restrict vx,
                                const REAL *restrict vx_next, const REAL *restrict vy) {
    const int64_t n_cells = (int64_t)s->nx * s->ny;
    const REAL coef = s->pres_coef, scale = s->relax_scale;
    REAL *restrict p = s->p + first;
    if (s->n_relax == 0) {
        for (int64_t j = 0; j < n; j++)
            p[j] -= coef * ((vx_next[j] - vx[j]) + (vy[j + 1] - vy[j]));
        return;
    }
    REAL divergence[EXACT_BLOCK], added[EXACT_BLOCK];
    for (int64_t j = 0; j < n; j++) {
        divergence[j] = (vx_next[j] - vx[j]) + (vy[j + 1] - vy[j]);
        added[j] = scale * divergence[j];
    }
    for (int32_t r = 0; r < s->n_relax; r++) {
        REAL *restrict psi = s->psi + r * n_cells + first;
        const REAL gain = s->relax_gain[r], decay = s->relax_decay[r], mean = s->relax_mean[r];
        for (int64_t j = 0; j < n; j++) {
            const REAL target = gain * divergence[j];
            const REAL offset = psi[j] - target;
            psi[j] = target + decay * offset;
            added[j] += mean * offset;
        }
    }
    for (int64_t j = 0; j < n; j++) p[j] += added[j] - coef * divergence[j];
}

/* The pressure of row i, then its walls, the damping of the layer and its solids. Each of these
 * concerns the row alone: in turn on every row, or each on the whole plane, gives the same bits. */
static void pressure_row_2d(const void *state, int32_t i) {
    const acfdtd2d *s = (const acfdtd2d *)state;
    const int64_t ny = s->ny, row = i * ny;
    REAL *restrict p = s->p + row;
    const REAL *vx = s->vx + row, *vy = s->vy + i * (ny + 1);

    const int64_t first_wall = first_entry_from(s->wall_index, s->n_wall, row);
    int64_t end_wall = first_wall;
    for (; end_wall < s->n_wall && s->wall_index[end_wall] < row + ny; end_wall++)
        s->wall_scratch[end_wall] = s->p[s->wall_index[end_wall]];

    for (int64_t j = 0; j < ny; j += EXACT_BLOCK) {
        const int64_t n = (ny - j < EXACT_BLOCK) ? ny - j : EXACT_BLOCK;
        advance_pressure_2d(s, row + j, n, vx + j, vx + ny + j, vy + j);
    }

    for (int64_t w = first_wall; w < end_wall; w++) {
        const int64_t index = s->wall_index[w];
        s->p[index] = s->p[index] * s->wall_from_updated[w] -
                      s->wall_scratch[w] * s->wall_from_previous[w];
    }
    if (s->has_layer) {
        const REAL g = s->cell[0][i];
        const REAL *restrict cell = s->cell[1];
        for (int64_t j = 0; j < ny; j++) p[j] *= g * cell[j];
    }
    if (s->has_rigid)
        for (int64_t j = s->solid_span[2 * i]; j < s->solid_span[2 * i + 1]; j++)
            if (s->p_keep[row + j] == 0) p[j] = 0;
}

/* Overwrite the prescribed pressure nodes, after the volume sources and before the rigid clamp. */
static void apply_prescribed_pressure_2d(const acfdtd2d *s) {
    for (int64_t k = 0; k < s->n_pres_pressure; k++) {
        const int64_t offset = s->absolute - s->pp_start[k];
        if (offset >= 0 && offset < s->pp_length[k])
            s->p[s->pp_index[k]] = s->pp_signal[k * s->pres_length + offset];
    }
}

void acfdtd2d_run(acfdtd2d *s, int64_t step_offset) {
    begin_run();

    row_plan plan = {.state = s, .begin = velocity_row_2d, .finish = pressure_row_2d};
    plan.team = team_for((int64_t)s->nx * s->ny);
    for (int part = 0; part <= plan.team; part++)
        plan.starts[part] = (int32_t)((int64_t)s->nx * part / plan.team);

    for (int64_t step = 0; step < s->n_steps; step++) {
        s->absolute = step_offset + step;
        drive_far_wall_2d(s);
        run_rows(&plan);

        for (int64_t source = 0; source < s->n_sources; source++)
            if (s->absolute < s->source_length)
                s->p[s->source_index[source]] +=
                    s->src_coef * s->source_signal[source * s->source_length + s->absolute];
        apply_prescribed_pressure_2d(s);

        /* The rows have zeroed their solids: only what was written since can be in one. */
        if (s->has_rigid) {
            zero_if_solid(s->p, s->p_keep, s->source_index, s->n_sources);
            zero_if_solid(s->p, s->p_keep, s->pp_index, s->n_pres_pressure);
        }

        for (int64_t receiver = 0; receiver < s->n_receivers; receiver++)
            s->recording[receiver * s->n_steps + step] = s->p[s->receiver_index[receiver]];
    }
    end_run();
}

/* ================================================= the pressure-only 2D kernel =========== */

/* The plane counterpart of acfdtd_scalar, and nearly the same thing: a plane of nx x ny cells is a
 * slab of nx x 1 x ny cells with rigid sides. It has no face along the axis of one cell, so the
 * Laplacian, the walls, the solids and the faces of the shell come out in the order
 * ac_fdtd.scalar2d.ScalarFDTD2D has them, and the 3D functions above do them: `wave` describes the
 * slab, y being its z. Started from previous == current (v = 0) it reproduces AcousticFDTD2D.
 *
 * What is its own: a loop for the air, without the faces of the missing axis; the pressure step of
 * the shell, whose terms the 2D reference adds in another order; and the prescribed sources. */
typedef struct {
    acfdtd_scalar wave;
    REAL vel_coef;  /* dt / (rho dx): the momentum step of a driven face */
    REAL pres_coef; /* rho c^2 dt / dx: what one face flux does to a cell */

    /* Driven velocity faces and prescribed windows, as ac_fdtd.scalar2d keeps them. A face is the
     * lower face of one cell: face_lower is -1 on the low wall, face_cell on the far one. face_value holds v^{n-1/2} per face
     * and is read on entry and written every step; face_drive / face_driven are per-step scratch.
     * A window is either a velocity window (kind 0, target = face) or a pressure window (target =
     * flat cell; kind 1, or 2 in the shell). window_added is what holding a cell has added to its last
     * value, which the next step takes away: kept across calls, and zero in the shell. Window values live in window_pool at window_offset. Windows are listed
     * in insertion order, which is the order the later-added-wins rule needs. */
    int64_t n_faces;
    const int64_t *face_cell;
    const int64_t *face_lower;
    const REAL *face_a_cell;  /* wall coefficient of the cell, 0 off the wall ring */
    const REAL *face_a_lower; /* wall coefficient of the cell below, 0 when there is none */
    const int32_t *face_closed;
    REAL *face_value;
    REAL *face_drive;
    int32_t *face_driven;

    int64_t n_windows;
    const int32_t *window_kind;
    const int64_t *window_target;
    const int64_t *window_start;
    const int64_t *window_length;
    const int64_t *window_offset;
    const REAL *window_pool;
    REAL *window_added;
} acfdtd2d_scalar;

size_t acfdtd2d_scalar_struct_size(void) { return sizeof(acfdtd2d_scalar); }

/* exact_air for a plane: cells with four open faces. */
static void exact_air_2d(const acfdtd_scalar *s, int64_t row, int64_t start, int64_t end) {
    const int64_t ny = s->nz;
    const REAL scale = s->lambda_squared;
    const REAL *restrict cur = s->current + row;
    REAL *restrict out = s->previous + row;
    for (int64_t j = start; j < end; j++) {
        const REAL here = cur[j];
        REAL lap = 0; /* 0 + d is not d when d is -0 */
        lap += cur[j + ny] - here;
        lap -= here - cur[j - ny];
        lap += cur[j + 1] - here;
        lap -= here - cur[j - 1];
        out[j] = (2 * here - out[j]) + scale * lap;
    }
}

/* wave_plane_exact for a plane: the wave update of row i up to the shell, then its wall cells. */
static void wave_row_2d(const acfdtd_scalar *s, int32_t i) {
    const int32_t ny = s->nz;
    const int64_t row = (int64_t)i * ny;
    const int32_t start = s->inner[4], end = s->inner[5];
    const int64_t first_wall = first_entry_from(s->wall_index, s->n_wall, row);
    int64_t wall = first_wall;
    for (; wall < s->n_wall && s->wall_index[wall] < row + ny; wall++)
        s->wall_scratch[wall] = s->previous[s->wall_index[wall]];

    int32_t low = 0, high = 0;
    if (s->has_rigid) {
        low = (int32_t)clamped(s->solid_span[2 * i], start, end);
        high = (int32_t)clamped(s->solid_span[2 * i + 1], start, end);
    }
    if (i == 0 || i == s->nx - 1 || ny < 3) {
        exact_cells(s, i, 0, start, end, low < high);
    } else {
        const int32_t first_air = (start > 0) ? start : 1;
        const int32_t end_air = (end < ny) ? end : ny - 1;
        if (low >= high) low = high = first_air; /* all of it is after the span */
        if (start == 0 && low > 0) exact_cell(s, i, 0, 0);
        exact_air_2d(s, row, first_air, low);
        exact_cells(s, i, 0, low, high, 1);
        exact_air_2d(s, row, high, end_air);
        if (end == ny && high < ny) exact_cell(s, i, 0, ny - 1);
    }

    finish_scalar_walls(s, first_wall, wall);
}

/* The CPML pressure step on n cells of one row, as ac_fdtd.scalar2d._apply_cpml adds it up:
 *     p^{n+1} = p^n - cp (((d_x / kappa_x + psi_px) + d_y / kappa_y) + psi_py)
 * The second axis comes in two terms, where the 3D reference adds each axis as a whole. As in
 * layer_divergence, an axis that is not damped leaves its memory at 0 untouched. */
static void layer_pressure_2d(const acfdtd_scalar *s, const int64_t *region, int64_t r, int64_t from,
                              int64_t n, int plain_y) {
    const int64_t i = region[CPML3_I0] + r, ny = s->nz, nj = region[CPML3_K1] - region[CPML3_K0];
    const int64_t c = from - region[CPML3_K0]; /* the first cell in the arrays of the region */
    const REAL inverse_dx = s->inverse_dx, cp = s->cpml_cp;
    const REAL *restrict vx = s->vx + region[CPML3_XFACES] + r * nj + c;
    const REAL *restrict vx_upper = vx + nj;
    const REAL *restrict vy = s->vz + region[CPML3_ZFACES] + r * (nj + 1) + c;
    REAL *restrict psi_x = s->psi_px + region[CPML3_CELLS] + r * nj + c;
    REAL *restrict psi_y = s->psi_pz + region[CPML3_CELLS] + r * nj + c;
    const REAL *restrict cur = s->current + i * ny + from;
    REAL *restrict out = s->previous + i * ny + from;
    const REAL *restrict kappa = s->kz_p + from, *restrict b = s->bz_p + from;
    const REAL *restrict a = s->az_p + from;
    REAL sum[EXACT_BLOCK];

    for (int64_t j = 0; j < n; j++) sum[j] = 0;
    layer_divergence(sum, psi_x, vx_upper, vx, n, inverse_dx, s->kx_p[i], s->bx_p[i], s->ax_p[i]);
    if (plain_y) {
        for (int64_t j = 0; j < n; j++)
            out[j] = cur[j] - cp * (sum[j] + (vy[j + 1] - vy[j]) * inverse_dx + 0);
    } else {
        for (int64_t j = 0; j < n; j++) {
            const REAL divergence = (vy[j + 1] - vy[j]) * inverse_dx;
            psi_y[j] = b[j] * psi_y[j] + a[j] * divergence;
            out[j] = cur[j] - cp * (sum[j] + divergence / kappa[j] + psi_y[j]);
        }
    }
}

/* The first half of row i: the wave update inside the shell, and the faces of the shell. */
static void begin_scalar_row_2d(const void *state, int32_t i) {
    const acfdtd_scalar *s = (const acfdtd_scalar *)state;
    if (i >= s->inner[0] && i < s->inner[1]) wave_row_2d(s, i);
    layer_velocity_plane(s, i);
}

/* The second half, once the faces above the row are written: the cells of the shell, which are its
 * alone (no wall and no driven face is in there), then the solids. */
static void finish_scalar_row_2d(const void *state, int32_t i) {
    const acfdtd_scalar *s = (const acfdtd_scalar *)state;
    for (int64_t k = 0; k < s->n_cpml_regions; k++) {
        const int64_t *region = s->cpml_region + k * CPML3_COLUMNS;
        if (i < region[CPML3_I0] || i >= region[CPML3_I1]) continue;
        const int64_t end = region[CPML3_K1];
        for (int64_t j = region[CPML3_K0]; j < end;) { /* damped, plain, damped */
            const int plain = j >= s->z_plain_p[0] && j < s->z_plain_p[1];
            int64_t to = plain ? s->z_plain_p[1] : (j < s->z_plain_p[0]) ? s->z_plain_p[0] : end;
            to = clamped(to, j + 1, (end - j < EXACT_BLOCK) ? end : j + EXACT_BLOCK);
            layer_pressure_2d(s, region, i - region[CPML3_I0], j, to - j, plain);
            j = to;
        }
    }
    if (s->has_rigid) zero_rigid_pressure(s, i, i + 1);
}

/* Driven velocity faces, as ac_fdtd.scalar2d._update_velocity_faces. Runs after the wall pass
 * and before the volume sources, and reads only `current` (p^n) while it adds to `previous`
 * (p^{n+1}), so the order among faces is the only order that matters: insertion order. */
static void update_velocity_faces_2d(acfdtd2d_scalar *s, int64_t absolute) {
    for (int64_t f = 0; f < s->n_faces; f++) s->face_driven[f] = 0;
    /* A window that is active overwrites its face's drive; the last one in insertion order wins. */
    for (int64_t w = 0; w < s->n_windows; w++) {
        if (s->window_kind[w] != 0) continue;
        const int64_t offset = absolute - s->window_start[w];
        if (offset < 0 || offset >= s->window_length[w]) continue;
        const int64_t f = s->window_target[w];
        s->face_drive[f] = s->window_pool[s->window_offset[w] + offset];
        s->face_driven[f] = 1;
    }

    const REAL *cur = s->wave.current;
    REAL *out = s->wave.previous;
    for (int64_t f = 0; f < s->n_faces; f++) {
        REAL *value = s->face_value + f;
        if (s->face_closed[f]) {
            *value = 0; /* a rigid obstacle touches the face: silent, held at zero */
            continue;
        }
        const int64_t c = s->face_cell[f];
        const int64_t l = s->face_lower[f];
        const int wall = c < 0 || l < 0; /* no cell beyond it, so no momentum step */
        const REAL free_value = wall ? *value : *value - s->vel_coef * (cur[c] - cur[l]);
        const REAL new_value = s->face_driven[f] ? s->face_drive[f] : free_value;
        const REAL delta = new_value - free_value;
        *value = new_value;

        const REAL amount = s->pres_coef * delta;
        if (c >= 0) out[c] += amount / (1 + s->face_a_cell[f]);
        if (l >= 0) out[l] -= amount / (1 + s->face_a_lower[f]);
    }
}

/* Prescribed pressure windows, as release and hold of ac_fdtd.three_level: after the volume sources,
 * in insertion order, the node is set to the sample while its window is active. */
static void apply_prescribed_pressure_scalar_2d(acfdtd2d_scalar *s, int64_t absolute) {
    REAL *p = s->wave.previous;
    for (int64_t w = 0; w < s->n_windows; w++)
        if (s->window_kind[w] != 0) p[s->window_target[w]] -= s->window_added[w];
    for (int64_t w = 0; w < s->n_windows; w++) {
        if (s->window_kind[w] == 0) continue;
        const int64_t cell = s->window_target[w];
        const int64_t offset = absolute - s->window_start[w];
        const int active = offset >= 0 && offset < s->window_length[w];
        const REAL value = active ? s->window_pool[s->window_offset[w] + offset] : p[cell];
        s->window_added[w] = (s->window_kind[w] == 2) ? 0 : value - p[cell];
        p[cell] = value;
    }
    /* Once all are done: two windows may hold the same cell. */
    for (int64_t w = 0; w < s->n_windows && s->wave.has_rigid; w++)
        if (s->window_kind[w] != 0) zero_if_solid(p, s->wave.p_keep, s->window_target + w, 1);
}

void acfdtd2d_scalar_run(acfdtd2d_scalar *s) {
    begin_run();
    acfdtd_scalar *wave = &s->wave;

    row_plan plan = {.state = wave, .begin = begin_scalar_row_2d, .finish = finish_scalar_row_2d};
    plan.team = team_for((int64_t)wave->nx * wave->nz);
    for (int part = 0; part <= plan.team; part++)
        plan.starts[part] = open_part_start(wave, part, plan.team);

    for (int64_t step = 0; step < wave->n_steps; step++) {
        const int64_t absolute = wave->step_offset + step;
        wave->at_start = absolute == 0;
        run_rows(&plan);
        /* The rows have zeroed their solids: what is written from here on is zeroed again if it is
         * in one. */
        update_velocity_faces_2d(s, absolute);
        inject_sources(wave, absolute);
        if (wave->has_rigid) {
            zero_if_solid(wave->previous, wave->p_keep, s->face_cell, s->n_faces);
            zero_if_solid(wave->previous, wave->p_keep, wave->source_index, wave->n_sources);
        }
        apply_prescribed_pressure_scalar_2d(s, absolute);

        /* Swap so `current` holds the newest level, then record from it. */
        REAL *swap = wave->current;
        wave->current = wave->previous;
        wave->previous = swap;

        for (int64_t rec = 0; rec < wave->n_receivers; rec++)
            wave->recording[rec * wave->n_steps + step] = wave->current[wave->receiver_index[rec]];
    }
    end_run();
}
