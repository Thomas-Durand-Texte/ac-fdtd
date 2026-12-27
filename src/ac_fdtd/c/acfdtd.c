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
 * making. A small persistent pthread pool is about sixty lines, has no external dependency at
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

#include <pthread.h>
#include <stddef.h>
#include <stdint.h>
#include <unistd.h>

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

    /* Soft volume sources, as ac_fdtd.scalar.ScalarFDTD._inject_sources: each adds
     * src_coef * (S[n] - S[n-1]) to its cell of the new level, after the wall solve, in insertion
     * order. The signals are concatenated in `source_pool`; source r owns
     * [source_offset[r], source_offset[r] + source_length[r]), indexed by the global step. */
    int64_t step_offset; /* the global step index of this chunk's first step */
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
     * velocity_lower = -1 and records 0, its face being closed. */
    int64_t n_velocity;
    const int64_t *velocity_cell;
    const int64_t *velocity_lower;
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
     * 0 without one. The 2D kernel's layout (acfdtd2d_scalar) with one more axis: the shell is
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
        s->previous[index] =
            ((2 * s->current[index] - (1 - a) * s->wall_scratch[w]) + scale * lap) / (1 + a);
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

/* The first entry of the wall table at or after a cell. The table is in increasing order. */
static int64_t first_wall_from(const acfdtd_scalar *s, int64_t cell) {
    int64_t low = 0, high = s->n_wall;
    while (low < high) {
        const int64_t middle = low + (high - low) / 2;
        if (s->wall_index[middle] < cell)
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
    const int64_t first_wall = first_wall_from(s, i * stride_x);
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

static pthread_mutex_t pool_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t work_ready = PTHREAD_COND_INITIALIZER;
static pthread_cond_t work_done = PTHREAD_COND_INITIALIZER;
static pthread_t workers[MAX_THREADS];

static int n_threads = 0;   /* workers including the calling thread */
static int outstanding = 0; /* helper threads still working on this sweep */
static uint64_t generation = 0;
static int stopping = 0;
static const void *shared_state = NULL;
static sweep_function shared_sweep = NULL;
static int32_t shared_extent = 0;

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
static void run_chunk(const void *state, sweep_function sweep, int32_t extent, int index) {
    const int32_t start = (int32_t)((int64_t)extent * index / n_threads);
    const int32_t end = (int32_t)((int64_t)extent * (index + 1) / n_threads);
    if (start < end) sweep(state, start, end);
}

static void *worker_main(void *argument) {
    const int index = (int)(intptr_t)argument;

    /* Starts at zero, and `generation` is reset to zero whenever the pool is rebuilt. Both
     * halves of that matter, and each one alone is a bug:
     *
     * Without the reset, a rebuilt pool's workers inherit a counter that already looks like
     * pending work, and each runs a chunk immediately against the *previous* run's state
     * pointer -- freed memory by then, and a bus error some distance from the cause.
     *
     * Reading the current generation here instead would fix that and introduce something
     * worse: a worker that finishes starting up after a sweep has been dispatched would decide
     * it had already done that sweep, never decrement the counter, and leave the dispatching
     * thread waiting for it forever. */
    uint64_t seen = 0;

    for (;;) {
        pthread_mutex_lock(&pool_lock);
        while (generation == seen && !stopping) pthread_cond_wait(&work_ready, &pool_lock);
        if (stopping) {
            pthread_mutex_unlock(&pool_lock);
            return NULL;
        }
        seen = generation;
        const void *state = shared_state;
        const sweep_function sweep = shared_sweep;
        const int32_t extent = shared_extent;
        pthread_mutex_unlock(&pool_lock);

        run_chunk(state, sweep, extent, index);

        pthread_mutex_lock(&pool_lock);
        if (--outstanding == 0) pthread_cond_signal(&work_done);
        pthread_mutex_unlock(&pool_lock);
    }
}

static void stop_pool(void) {
    if (n_threads <= 1) {
        n_threads = 0;
        return;
    }
    pthread_mutex_lock(&pool_lock);
    stopping = 1;
    pthread_cond_broadcast(&work_ready);
    pthread_mutex_unlock(&pool_lock);
    for (int index = 1; index < n_threads; index++) pthread_join(workers[index], NULL);

    pthread_mutex_lock(&pool_lock);
    stopping = 0;
    outstanding = 0;
    generation = 0;
    shared_state = NULL;
    pthread_mutex_unlock(&pool_lock);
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

/* Set the thread count; 0 asks for the default above. Returns what was set. */
int acfdtd_set_threads(int requested) {
    if (requested <= 0) requested = default_threads();
    if (requested > MAX_THREADS) requested = MAX_THREADS;
    if (requested == n_threads) return n_threads;

    stop_pool();
    n_threads = requested;
    for (int index = 1; index < n_threads; index++)
        pthread_create(&workers[index], NULL, worker_main, (void *)(intptr_t)index);
    return n_threads;
}

int acfdtd_thread_count(void) {
    if (n_threads == 0) acfdtd_set_threads(0);
    return n_threads;
}

/* The calling thread takes chunk 0 itself rather than waiting: one fewer context switch per
 * sweep, and it keeps the serial case free of any pool machinery at all. */
static void dispatch(const void *state, sweep_function sweep, int32_t extent) {
    if (n_threads <= 1) {
        run_chunk(state, sweep, extent, 0);
        return;
    }

    pthread_mutex_lock(&pool_lock);
    shared_state = state;
    shared_sweep = sweep;
    shared_extent = extent;
    outstanding = n_threads - 1;
    generation++;
    pthread_cond_broadcast(&work_ready);
    pthread_mutex_unlock(&pool_lock);

    run_chunk(state, sweep, extent, 0);

    pthread_mutex_lock(&pool_lock);
    while (outstanding > 0) pthread_cond_wait(&work_done, &pool_lock);
    pthread_mutex_unlock(&pool_lock);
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
    if (n_threads == 0) acfdtd_set_threads(0);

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
}

/* Steps [first, last) of a chunk, as above. Leaves the newest level in `current`, having swapped the
 * two pointers once per step. The caller tracks which of its two arrays that is by counting steps. */
void acfdtd_scalar_run(acfdtd_scalar *s, int64_t first, int64_t last) {
    if (n_threads == 0) acfdtd_set_threads(0);

    for (int64_t step = first; step < last; step++) {
        const int64_t absolute = s->step_offset + step;

        /* Velocity probes read p^n, before the update replaces anything. */
        for (int64_t r = 0; r < s->n_velocity; r++) {
            const int64_t lower = s->velocity_lower[r];
            s->velocity_difference[r * s->n_steps + step] =
                (lower >= 0) ? s->current[s->velocity_cell[r]] - s->current[lower] : (REAL)0;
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

        /* Soft sources after the wall solve, so a source on a wall cell is not divided by 1 + a.
         * The difference is formed in REAL first, as the reference forms it in its dtype, and a
         * zero difference is skipped as it skips it. One step past the end injects -S[-1]. */
        for (int64_t src = 0; src < s->n_sources; src++) {
            const int64_t length = s->source_length[src];
            if (absolute > length) continue;
            const REAL *sig = s->source_pool + s->source_offset[src];
            const REAL now = (absolute < length) ? sig[absolute] : (REAL)0;
            const REAL prev = (absolute > 0) ? sig[absolute - 1] : (REAL)0;
            const REAL delta = now - prev;
            if (delta != 0) s->previous[s->source_index[src]] += s->src_coef * delta;
        }

        /* Last, after walls and sources: a source in a solid cell is undone here, as there. */
        if (zeroes_in_sweep(s)) {
            for (int64_t src = 0; src < s->n_sources; src++)
                if (s->p_keep[s->source_index[src]] == 0) s->previous[s->source_index[src]] = 0;
        } else if (s->has_rigid) {
            dispatch(s, zero_rigid_sweep, s->nx);
        }

        REAL *swap = s->current;
        s->current = s->previous;
        s->previous = swap;

        for (int64_t r = 0; r < s->n_receivers; r++)
            s->recording[r * s->n_steps + step] = s->current[s->receiver_index[r]];
    }
}

/* ============================================================= the 2D kernel ============ */

/* The plane counterpart of the pressure-velocity kernel above: two velocity components instead
 * of three, the inner (contiguous) axis is y, and the cell measure is an area. The derivation,
 * the stored-state pairing (p^n, v^{n-1/2}), and the wall / layer / relaxation treatment are all
 * identical to the 3D kernel and to ac_fdtd.scheme2d; only the indexing loses an axis. The struct
 * is mirrored field for field by a ctypes Structure, and acfdtd2d_struct_size lets a test check
 * that the two still agree. It shares the one thread pool, so there is nothing new below the
 * sweeps. */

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

    /* Prescribed (hard) sources — the counterpart of add_prescribed_source in the reference scheme,
     * the building block of a shaped velocity/pressure source. Each one overwrites a node inside its
     * window [start, start+pres_length): a pressure source sets p; a velocity source sets vx or vy
     * (its axis). Indices are flat offsets into the matching array. The signals are rows of
     * pres_length. Timing matches the reference: velocity before the pressure update reads it,
     * pressure as the last write before the rigid-cell clamp. */
    int64_t n_pres_pressure;
    int64_t n_pres_velocity;
    int64_t pres_length;
    const int64_t *pp_index;
    const int64_t *pp_start;
    const REAL *pp_signal; /* n_pres_pressure rows of pres_length */
    const int32_t *pv_axis;
    const int64_t *pv_index;
    const int64_t *pv_start;
    const REAL *pv_signal; /* n_pres_velocity rows of pres_length */
} acfdtd2d;

size_t acfdtd2d_struct_size(void) { return sizeof(acfdtd2d); }

/* Velocity, layer damping folded in. vx owns the lower face on the outer axis (i), vy the lower
 * face on the inner axis (j); the loop bounds hold the four wall faces at zero without a test. */
static void update_velocity_2d(const acfdtd2d *s, int32_t i_start, int32_t i_end) {
    const int32_t ny = s->ny;
    const REAL c = s->vel_coef;

    for (int32_t i = i_start; i < i_end; i++) {
        const REAL fx = s->cell[0][i];
        const REAL *p = s->p + (int64_t)i * ny;

        REAL *vy = s->vy + (int64_t)i * (ny + 1);
        for (int32_t j = 1; j < ny; j++)
            vy[j] = (vy[j] - c * (p[j] - p[j - 1])) * (fx * s->face[1][j]);

        if (i >= 1) {
            REAL *vx = s->vx + (int64_t)i * ny;
            const REAL *pi = p - ny;
            const REAL gx = s->face[0][i];
            for (int32_t j = 0; j < ny; j++)
                vx[j] = (vx[j] - c * (p[j] - pi[j])) * (gx * s->cell[1][j]);
        }
    }
}

/* Pressure, including the relaxation states; no layer damping here, for the same reason as 3D. */
static void update_pressure_2d(const acfdtd2d *s, int32_t i_start, int32_t i_end) {
    const int32_t ny = s->ny;
    const int64_t n_cells = (int64_t)s->nx * ny;
    const REAL coef = s->pres_coef;
    const int32_t n_relax = s->n_relax;

    for (int32_t i = i_start; i < i_end; i++) {
        const int64_t row = (int64_t)i * ny;
        REAL *p = s->p + row;
        const REAL *vx = s->vx + row;
        const REAL *vx_next = s->vx + row + ny;
        const REAL *vy = s->vy + (int64_t)i * (ny + 1);

        for (int32_t j = 0; j < ny; j++) {
            const REAL divergence = (vx_next[j] - vx[j]) + (vy[j + 1] - vy[j]);

            REAL added = s->relax_scale * divergence;
            for (int32_t r = 0; r < n_relax; r++) {
                REAL *state = s->psi + (int64_t)r * n_cells + row;
                const REAL target = s->relax_gain[r] * divergence;
                const REAL offset = state[j] - target;
                state[j] = target + s->relax_decay[r] * offset;
                added += s->relax_mean[r] * offset;
            }
            p[j] += added - coef * divergence;
        }
    }
}

static void damp_pressure_2d(const acfdtd2d *s, int32_t i_start, int32_t i_end) {
    const int32_t ny = s->ny;
    for (int32_t i = i_start; i < i_end; i++) {
        REAL *p = s->p + (int64_t)i * ny;
        const REAL g = s->cell[0][i];
        for (int32_t j = 0; j < ny; j++) p[j] *= g * s->cell[1][j];
    }
}

/* Hold the velocity at zero on every face touching a solid cell, after the velocity update and
 * before the pressure update reads it. Multiplying by the 0/1 open-face masks is v.n = 0 on those
 * faces and a no-op everywhere else; it follows the write pattern of update_velocity_2d so a thread
 * touches only its own block. The boundary faces are already zero, so masking them is harmless. */
static void mask_velocity_2d(const acfdtd2d *s, int32_t i_start, int32_t i_end) {
    const int32_t ny = s->ny;
    for (int32_t i = i_start; i < i_end; i++) {
        REAL *vy = s->vy + (int64_t)i * (ny + 1);
        const uint8_t *vyo = s->vy_open + (int64_t)i * (ny + 1);
        for (int32_t j = 0; j < ny + 1; j++) vy[j] *= (REAL)vyo[j];

        if (i >= 1) {
            REAL *vx = s->vx + (int64_t)i * ny;
            const uint8_t *vxo = s->vx_open + (int64_t)i * ny;
            for (int32_t j = 0; j < ny; j++) vx[j] *= (REAL)vxo[j];
        }
    }
}

/* Hold the pressure at zero on solid cells, as the last field operation of the step. With every
 * bounding face already zeroed this is what the divergence would give anyway; it is applied
 * explicitly so the recorded state has exact zeros inside solids. */
static void zero_rigid_pressure_2d(const acfdtd2d *s, int32_t i_start, int32_t i_end) {
    const int32_t ny = s->ny;
    for (int32_t i = i_start; i < i_end; i++) {
        REAL *p = s->p + (int64_t)i * ny;
        const uint8_t *keep = s->p_keep + (int64_t)i * ny;
        for (int32_t j = 0; j < ny; j++) p[j] *= (REAL)keep[j];
    }
}

static void velocity_sweep_2d(const void *state, int32_t start, int32_t end) {
    update_velocity_2d((const acfdtd2d *)state, start, end);
}
static void pressure_sweep_2d(const void *state, int32_t start, int32_t end) {
    update_pressure_2d((const acfdtd2d *)state, start, end);
}
static void damping_sweep_2d(const void *state, int32_t start, int32_t end) {
    damp_pressure_2d((const acfdtd2d *)state, start, end);
}
static void mask_velocity_sweep_2d(const void *state, int32_t start, int32_t end) {
    mask_velocity_2d((const acfdtd2d *)state, start, end);
}
static void zero_pressure_sweep_2d(const void *state, int32_t start, int32_t end) {
    zero_rigid_pressure_2d((const acfdtd2d *)state, start, end);
}

static void gather_walls_2d(const acfdtd2d *s) {
    for (int64_t w = 0; w < s->n_wall; w++) s->wall_scratch[w] = s->p[s->wall_index[w]];
}

static void finish_walls_2d(const acfdtd2d *s) {
    for (int64_t w = 0; w < s->n_wall; w++) {
        const int64_t index = s->wall_index[w];
        s->p[index] = s->p[index] * s->wall_from_updated[w] -
                      s->wall_scratch[w] * s->wall_from_previous[w];
    }
}

/* Overwrite the prescribed velocity faces for this step, after the velocity update and before the
 * pressure update reads them (a driven piston). Serial: the count is small and scattered. */
static void apply_prescribed_velocity_2d(const acfdtd2d *s, int64_t absolute) {
    for (int64_t k = 0; k < s->n_pres_velocity; k++) {
        const int64_t offset = absolute - s->pv_start[k];
        if (offset >= 0 && offset < s->pres_length) {
            REAL *v = (s->pv_axis[k] == 0) ? s->vx : s->vy;
            v[s->pv_index[k]] = s->pv_signal[k * s->pres_length + offset];
        }
    }
}

/* Overwrite the prescribed pressure nodes, after the volume sources and before the rigid clamp. */
static void apply_prescribed_pressure_2d(const acfdtd2d *s, int64_t absolute) {
    for (int64_t k = 0; k < s->n_pres_pressure; k++) {
        const int64_t offset = absolute - s->pp_start[k];
        if (offset >= 0 && offset < s->pres_length)
            s->p[s->pp_index[k]] = s->pp_signal[k * s->pres_length + offset];
    }
}

void acfdtd2d_run(acfdtd2d *s, int64_t step_offset) {
    if (n_threads == 0) acfdtd_set_threads(0);

    for (int64_t step = 0; step < s->n_steps; step++) {
        const int64_t absolute = step_offset + step;

        dispatch(s, velocity_sweep_2d, s->nx);
        if (s->n_pres_velocity) apply_prescribed_velocity_2d(s, absolute);
        if (s->has_rigid) dispatch(s, mask_velocity_sweep_2d, s->nx);

        if (s->n_wall) gather_walls_2d(s);
        dispatch(s, pressure_sweep_2d, s->nx);
        if (s->n_wall) finish_walls_2d(s);
        if (s->has_layer) dispatch(s, damping_sweep_2d, s->nx);

        for (int64_t source = 0; source < s->n_sources; source++)
            if (absolute < s->source_length)
                s->p[s->source_index[source]] +=
                    s->src_coef * s->source_signal[source * s->source_length + absolute];

        if (s->n_pres_pressure) apply_prescribed_pressure_2d(s, absolute);
        if (s->has_rigid) dispatch(s, zero_pressure_sweep_2d, s->nx);

        for (int64_t receiver = 0; receiver < s->n_receivers; receiver++)
            s->recording[receiver * s->n_steps + step] = s->p[s->receiver_index[receiver]];
    }
}

/* ================================================= the pressure-only 2D kernel =========== */

/* The plane counterpart of acfdtd_scalar: the pressure-velocity 2D scheme with the velocity
 * eliminated, so two cell arrays instead of three and one sweep instead of two. It is the same
 * scheme, not an approximation -- started from previous == current (v = 0) it reproduces
 * AcousticFDTD2D to the last bit -- and it mirrors ac_fdtd.scalar2d.ScalarFDTD2D: a Neumann
 * (mirrored-ghost) Laplacian for rigid walls, closed faces next to a solid cell for obstacles, and
 * the three-level locally-reacting wall relation (1+a) p^{n+1} = 2 p^n - (1-a) p^{n-1} + lam^2 L_N,
 * applied as a post-pass on the wall cells. An open boundary is the CFS-CPML shell of
 * ac_fdtd.cpml2d: a p-v + CPML update on the shell cells that overwrites the scalar update there,
 * with its velocity and memory fields stored in the shell only (see cpml_velocity_2d). */
typedef struct {
    int32_t nx, ny;
    int64_t n_wall;
    int64_t n_sources;
    int64_t n_receivers;
    int64_t n_steps;
    int64_t source_length;
    REAL lambda_squared; /* (c dt / dx)^2 */
    REAL src_coef;       /* rho c^2 dt */
    REAL vel_coef;       /* dt / (rho dx): the momentum step of a driven face */
    REAL pres_coef;      /* rho c^2 dt / dx: what one face flux does to a cell */

    REAL *current;
    REAL *previous; /* the oldest level, overwritten with the newest; pointers swap each step */

    /* Rigid obstacles (0/1 face-open factors and a solid-cell mask), all NULL when has_rigid is 0. */
    const uint8_t *x_open; /* (nx-1)*ny: 0 on x-faces touching a solid, else 1 */
    const uint8_t *y_open; /* nx*(ny-1): 0 on y-faces touching a solid, else 1 */
    const uint8_t *p_keep; /* nx*ny: 0 on solid cells, else 1 */
    int32_t has_rigid;

    /* Locally-reacting walls, as the three-level relation. wall_a is a = c dt xi / (2 dx), summed
     * over the walls at a corner; wall_scratch saves p^{n-1} at the wall cells before the sweep. */
    const int64_t *wall_index;
    const REAL *wall_a;
    REAL *wall_scratch;

    const int64_t *source_index;
    const REAL *source_signal; /* n_sources rows of source_length */

    const int64_t *receiver_index;
    REAL *recording; /* n_receivers rows of n_steps */

    /* Driven velocity faces and prescribed windows, as ac_fdtd.scalar2d keeps them. A face is the
     * lower face of one cell: face_lower is -1 on a wall line. face_value holds v^{n-1/2} per face
     * and is read on entry and written every step; face_drive / face_driven are per-step scratch.
     * A window is either a velocity window (kind 0, target = face) or a pressure window (kind 1,
     * target = flat cell); window values live in window_pool at window_offset. Windows are listed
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

    /* The CFS-CPML shell, as ac_fdtd.scalar2d._apply_cpml computes it; n_cpml_regions is 0 without
     * one. The shell is cut into disjoint rectangles, one per lined wall (the x slabs take the
     * corners), and each region stores its own cells and every face bordering them: psi_px,
     * psi_py on (i1-i0)*(j1-j0) cells, vx and psi_vx on (i1-i0+1)*(j1-j0) faces, vy and psi_vy on
     * (i1-i0)*(j1-j0+1) faces, row-major with y contiguous, at the offsets in cpml_region. A face
     * on the border between two regions is therefore stored twice; both copies see the same
     * pressure and the same profiles, so they stay equal to the last bit, and no region ever
     * reads another's storage -- which is what lets the regions run without any synchronisation
     * beyond the one barrier between the face sweep and the cell sweep. The domain's own wall
     * lines (face 0 and face n) are never updated and stay at zero, as in the reference. Units
     * are the dispatch extents: one velocity unit per face row, one pressure unit per cell row. */
    int64_t n_cpml_regions;
    const int64_t *cpml_region; /* CPML_COLUMNS entries per region, see the enum below */
    int32_t cpml_velocity_units;
    int32_t cpml_pressure_units;
    REAL inverse_dx; /* 1/dx: the CPML gradients carry it explicitly */
    REAL cpml_cv;    /* dt / rho */
    REAL cpml_cp;    /* rho c^2 dt */
    /* Profiles from cpml_axis_profiles: _p at cell centres (n), _v at faces (n + 1). */
    const REAL *kx_p, *bx_p, *ax_p;
    const REAL *ky_p, *by_p, *ay_p;
    const REAL *kx_v, *bx_v, *ax_v;
    const REAL *ky_v, *by_v, *ay_v;
    REAL *vx, *psi_vx;
    REAL *vy, *psi_vy;
    REAL *psi_px, *psi_py;
} acfdtd2d_scalar;

/* Columns of one row of cpml_region: the rectangle [i0, i1) x [j0, j1), the region's offsets into
 * the cell, x-face and y-face pools, and the first velocity and pressure unit it owns. */
enum {
    CPML_I0,
    CPML_I1,
    CPML_J0,
    CPML_J1,
    CPML_CELLS,
    CPML_XFACES,
    CPML_YFACES,
    CPML_VUNIT,
    CPML_PUNIT,
    CPML_COLUMNS
};

size_t acfdtd2d_scalar_struct_size(void) { return sizeof(acfdtd2d_scalar); }

/* The discrete Laplacian of ac_fdtd.scalar2d._laplacian at one cell, accumulated in the same
 * order as the NumPy code: the x-face flux on the upper side, then the lower side, then the same
 * on y. Each term is the face flux times its open-face mask when obstacles exist. The order is
 * part of the contract (the compiled kernel is checked bit for bit against the NumPy reference),
 * because a different summation of the same terms rounds differently. */
static inline REAL laplacian_2d(const acfdtd2d_scalar *s, int32_t i, int32_t j) {
    const int32_t nx = s->nx, ny = s->ny;
    const int64_t c = (int64_t)i * ny + j;
    const REAL *cur = s->current;
    const REAL here = cur[c];
    REAL lap = 0;
    if (!s->has_rigid) {
        if (i < nx - 1) lap += cur[c + ny] - here;
        if (i > 0) lap -= here - cur[c - ny];
        if (j < ny - 1) lap += cur[c + 1] - here;
        if (j > 0) lap -= here - cur[c - 1];
    } else {
        if (i < nx - 1) lap += (REAL)s->x_open[c] * (cur[c + ny] - here);
        if (i > 0) lap -= (REAL)s->x_open[c - ny] * (here - cur[c - ny]);
        if (j < ny - 1) lap += (REAL)s->y_open[(int64_t)i * (ny - 1) + j] * (cur[c + 1] - here);
        if (j > 0) lap -= (REAL)s->y_open[(int64_t)i * (ny - 1) + j - 1] * (here - cur[c - 1]);
    }
    return lap;
}

/* One sweep writes the new level into `previous` from `current` (p^n) and `previous` (p^{n-1}).
 * The y axis is contiguous. The rigid-wall Neumann condition is the boundary test on each face
 * contributing nothing off the grid; obstacles close individual interior faces via the masks. */
static void scalar_sweep_2d(const acfdtd2d_scalar *s, int32_t i_start, int32_t i_end) {
    const REAL scale = s->lambda_squared;

    for (int32_t i = i_start; i < i_end; i++) {
        const int64_t row = (int64_t)i * s->ny;
        const REAL *cur = s->current + row;
        REAL *out = s->previous + row;
        for (int32_t j = 0; j < s->ny; j++) {
            out[j] = 2 * cur[j] - out[j] + scale * laplacian_2d(s, i, j);
        }
    }
}

static void zero_rigid_pressure_scalar_2d(const acfdtd2d_scalar *s, int32_t i_start, int32_t i_end) {
    const int32_t ny = s->ny;
    for (int32_t i = i_start; i < i_end; i++) {
        REAL *p = s->previous + (int64_t)i * ny;
        const uint8_t *keep = s->p_keep + (int64_t)i * ny;
        for (int32_t j = 0; j < ny; j++) p[j] *= (REAL)keep[j];
    }
}

static void scalar_sweep_2d_dispatch(const void *state, int32_t start, int32_t end) {
    scalar_sweep_2d((const acfdtd2d_scalar *)state, start, end);
}
static void zero_scalar_pressure_dispatch_2d(const void *state, int32_t start, int32_t end) {
    zero_rigid_pressure_scalar_2d((const acfdtd2d_scalar *)state, start, end);
}

/* Three-level wall post-pass, as ac_fdtd.scalar2d._apply_impedance_walls:
 * (1 + a) p^{n+1} = 2 p^n - (1 - a) p^{n-1} + lam^2 L_N(p^n), evaluated at the wall cells from
 * the same Laplacian the sweep used (recomputed here, not read back, so the sweep's values at
 * these cells are simply overwritten). */
static void finish_scalar_walls_2d(acfdtd2d_scalar *s) {
    const REAL scale = s->lambda_squared;
    for (int64_t w = 0; w < s->n_wall; w++) {
        const int64_t index = s->wall_index[w];
        const int32_t i = (int32_t)(index / s->ny);
        const int32_t j = (int32_t)(index % s->ny);
        const REAL a = s->wall_a[w];
        const REAL here = s->current[index];
        const REAL before = s->wall_scratch[w];
        s->previous[index] =
            (2 * here - (1 - a) * before + scale * laplacian_2d(s, i, j)) / (1 + a);
    }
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

    const REAL *cur = s->current;
    REAL *out = s->previous;
    for (int64_t f = 0; f < s->n_faces; f++) {
        REAL *value = s->face_value + f;
        if (s->face_closed[f]) {
            *value = 0; /* a rigid obstacle touches the face: silent, held at zero */
            continue;
        }
        const int64_t c = s->face_cell[f];
        const int64_t l = s->face_lower[f];
        const REAL free_value = (l >= 0) ? *value - s->vel_coef * (cur[c] - cur[l]) : *value;
        const REAL new_value = s->face_driven[f] ? s->face_drive[f] : free_value;
        const REAL delta = new_value - free_value;
        *value = new_value;

        const REAL amount = s->pres_coef * delta;
        out[c] += amount / (1 + s->face_a_cell[f]);
        if (l >= 0) out[l] -= amount / (1 + s->face_a_lower[f]);
    }
}

/* The region a dispatch unit belongs to: there are at most four, so a scan is as fast as any
 * lookup. `column` is CPML_VUNIT or CPML_PUNIT; `rows_extra` is 1 for face rows (one more than
 * cell rows), 0 for cell rows. */
static const int64_t *cpml_region_of(const acfdtd2d_scalar *s, int32_t unit, int column,
                                     int rows_extra) {
    for (int64_t k = 0; k < s->n_cpml_regions; k++) {
        const int64_t *region = s->cpml_region + k * CPML_COLUMNS;
        const int64_t rows = region[CPML_I1] - region[CPML_I0] + rows_extra;
        if (unit >= region[column] && unit < region[column] + rows) return region;
    }
    return NULL;
}

/* The CPML velocity step of ac_fdtd.scalar2d._apply_cpml, one face row per unit: the x faces of
 * row i0 + r and, while r is a cell row, the y faces of that cell row. Per face, in the
 * reference's operation order:
 *     g = (p_upper - p_lower) * (1/dx)
 *     g = g * open, 0 on a face touching a solid, whose psi and v then stay at 0
 *     psi = b psi + a g
 *     v = v - cv (g / kappa + psi)
 * reading only p^n (`current`), so every face is independent of every other. */
static void cpml_velocity_2d(const acfdtd2d_scalar *s, int32_t start, int32_t end) {
    const int32_t nx = s->nx, ny = s->ny;
    const REAL inverse_dx = s->inverse_dx, cv = s->cpml_cv;
    const REAL *cur = s->current;
    for (int32_t unit = start; unit < end; unit++) {
        const int64_t *region = cpml_region_of(s, unit, CPML_VUNIT, 1);
        const int64_t i0 = region[CPML_I0], i1 = region[CPML_I1];
        const int64_t j0 = region[CPML_J0], j1 = region[CPML_J1];
        const int64_t nj = j1 - j0;
        const int64_t r = unit - region[CPML_VUNIT];

        const int64_t fi = i0 + r; /* x face between cells fi - 1 and fi */
        if (fi > 0 && fi < nx) {
            REAL *v = s->vx + region[CPML_XFACES] + r * nj;
            REAL *psi = s->psi_vx + region[CPML_XFACES] + r * nj;
            const REAL b = s->bx_v[fi], a = s->ax_v[fi], kappa = s->kx_v[fi];
            for (int64_t c = 0; c < nj; c++) {
                const int64_t here = fi * ny + j0 + c;
                REAL g = (cur[here] - cur[here - ny]) * inverse_dx;
                if (s->has_rigid) g *= (REAL)s->x_open[here - ny];
                psi[c] = b * psi[c] + a * g;
                v[c] = v[c] - cv * (g / kappa + psi[c]);
            }
        }

        if (r < i1 - i0) {
            const int64_t i = i0 + r;
            REAL *v = s->vy + region[CPML_YFACES] + r * (nj + 1);
            REAL *psi = s->psi_vy + region[CPML_YFACES] + r * (nj + 1);
            for (int64_t c = 0; c <= nj; c++) {
                const int64_t fj = j0 + c; /* y face between cells fj - 1 and fj */
                if (fj <= 0 || fj >= ny) continue;
                const int64_t here = i * ny + fj;
                REAL g = (cur[here] - cur[here - 1]) * inverse_dx;
                if (s->has_rigid) g *= (REAL)s->y_open[i * (ny - 1) + fj - 1];
                psi[c] = s->by_v[fj] * psi[c] + s->ay_v[fj] * g;
                v[c] = v[c] - cv * (g / s->ky_v[fj] + psi[c]);
            }
        }
    }
}

/* The CPML pressure step, one cell row per unit, overwriting p^{n+1} (`previous`) on the shell:
 *     d_x = (vx_upper - vx_lower) * (1/dx),   psi_px = b psi_px + a d_x     (same on y)
 *     p^{n+1} = p^n - cp (d_x / kappa_x + psi_px + d_y / kappa_y + psi_py)
 * summed left to right, as NumPy does. Reads only this region's faces, written by the previous
 * sweep. */
static void cpml_pressure_2d(const acfdtd2d_scalar *s, int32_t start, int32_t end) {
    const int32_t ny = s->ny;
    const REAL inverse_dx = s->inverse_dx, cp = s->cpml_cp;
    const REAL *cur = s->current;
    REAL *out = s->previous;
    for (int32_t unit = start; unit < end; unit++) {
        const int64_t *region = cpml_region_of(s, unit, CPML_PUNIT, 0);
        const int64_t j0 = region[CPML_J0], nj = region[CPML_J1] - j0;
        const int64_t r = unit - region[CPML_PUNIT];
        const int64_t i = region[CPML_I0] + r;

        const REAL *vx_lower = s->vx + region[CPML_XFACES] + r * nj;
        const REAL *vx_upper = vx_lower + nj;
        const REAL *vy = s->vy + region[CPML_YFACES] + r * (nj + 1);
        REAL *psi_x = s->psi_px + region[CPML_CELLS] + r * nj;
        REAL *psi_y = s->psi_py + region[CPML_CELLS] + r * nj;
        const REAL bx = s->bx_p[i], ax = s->ax_p[i], kx = s->kx_p[i];
        for (int64_t c = 0; c < nj; c++) {
            const int64_t j = j0 + c;
            const REAL divergence_x = (vx_upper[c] - vx_lower[c]) * inverse_dx;
            psi_x[c] = bx * psi_x[c] + ax * divergence_x;
            const REAL divergence_y = (vy[c + 1] - vy[c]) * inverse_dx;
            psi_y[c] = s->by_p[j] * psi_y[c] + s->ay_p[j] * divergence_y;
            const int64_t cell = (int64_t)i * ny + j;
            out[cell] = cur[cell] - cp * (divergence_x / kx + psi_x[c] + divergence_y / s->ky_p[j] +
                                          psi_y[c]);
        }
    }
}

static void cpml_velocity_dispatch_2d(const void *state, int32_t start, int32_t end) {
    cpml_velocity_2d((const acfdtd2d_scalar *)state, start, end);
}
static void cpml_pressure_dispatch_2d(const void *state, int32_t start, int32_t end) {
    cpml_pressure_2d((const acfdtd2d_scalar *)state, start, end);
}

/* Prescribed pressure windows, as ac_fdtd.scalar2d._apply_prescribed_pressure: after the volume
 * sources, in insertion order, the node is set to the sample while its window is active. */
static void apply_prescribed_pressure_scalar_2d(acfdtd2d_scalar *s, int64_t absolute) {
    for (int64_t w = 0; w < s->n_windows; w++) {
        if (s->window_kind[w] != 1) continue;
        const int64_t offset = absolute - s->window_start[w];
        if (offset < 0 || offset >= s->window_length[w]) continue;
        s->previous[s->window_target[w]] = s->window_pool[s->window_offset[w] + offset];
    }
}

void acfdtd2d_scalar_run(acfdtd2d_scalar *s, int64_t step_offset) {
    if (n_threads == 0) acfdtd_set_threads(0);

    for (int64_t step = 0; step < s->n_steps; step++) {
        const int64_t absolute = step_offset + step;

        /* Save p^{n-1} at the wall cells before the sweep overwrites `previous`. */
        for (int64_t w = 0; w < s->n_wall; w++) s->wall_scratch[w] = s->previous[s->wall_index[w]];

        dispatch(s, scalar_sweep_2d_dispatch, s->nx);
        finish_scalar_walls_2d(s);
        update_velocity_faces_2d(s, absolute);

        /* The CPML shell overwrites the scalar update on its cells, after the walls (which never
         * reach a shell cell) and the driven faces (refused next to the shell), before the
         * sources: the reference's order. Faces first, then cells, a barrier between. */
        if (s->n_cpml_regions) {
            dispatch(s, cpml_velocity_dispatch_2d, s->cpml_velocity_units);
            dispatch(s, cpml_pressure_dispatch_2d, s->cpml_pressure_units);
        }

        /* Soft volume sources: the DIFFERENCE S_n - S_{n-1} (the eliminated divergence carries the
         * previous sample). Written into the new level, matching the reference's order. The rows
         * are zero-padded past their own length, so the sample before the window's end is read
         * at absolute == source_length too, exactly as the NumPy code does. */
        for (int64_t src = 0; src < s->n_sources; src++) {
            if (absolute <= s->source_length) {
                const REAL *sig = s->source_signal + src * s->source_length;
                const REAL now = (absolute < s->source_length) ? sig[absolute] : (REAL)0;
                const REAL prev = (absolute > 0) ? sig[absolute - 1] : (REAL)0;
                const REAL delta = now - prev;
                if (delta != 0) s->previous[s->source_index[src]] += s->src_coef * delta;
            }
        }
        apply_prescribed_pressure_scalar_2d(s, absolute);

        if (s->has_rigid) dispatch(s, zero_scalar_pressure_dispatch_2d, s->nx);

        /* Swap so `current` holds the newest level, then record from it. */
        REAL *swap = s->current;
        s->current = s->previous;
        s->previous = swap;

        for (int64_t rec = 0; rec < s->n_receivers; rec++)
            s->recording[rec * s->n_steps + step] = s->current[s->receiver_index[rec]];
    }
}
