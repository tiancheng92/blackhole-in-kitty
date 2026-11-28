#pragma once
typedef struct Params {
    int width, height;
    float scale, ce, se, cr, sr, yaw, spin, isco, time, gain, radial, beta, radius, course, thrustG, rateLevel;
    int wormhole, closeView, shadowImage;
    float ringAngle, boatAngle, gap, stationRange, shutterTime;
    float destX, destY, destZ, kerrObserver, diskLatitude, diskAzimuth;
    float heading, pitch, berthHeading, berthPitch;
    float tangentBeta, observerAngle, observerLatitude, stationDirection[3];
    float latitudeBeta, accelerationG[3];
    float solarDays, louverOpen[2];
} Params;

#define PANEL_FLUX_GROUPS 32
#define RAY_GRID_STRIDE 8
#define DEST_ANGLES 512
#define DEST_RADII 384
#define MAX_ELLIS_ARC_PIXELS 65536u
#define ELLIS_ARC_PIXEL_BYTES 416u
#define SOLAR_EPHEMERIS_BYTES (13 * 16)
#define RING_MU 12
#define RING_MODES 6
#define RING_ALBEDOS 17
#define RING_DEPTHS 45
#define RING_PAIRS (RING_MU*(RING_MU+1)/2)
#define RING_TABLE_BYTES (RING_DEPTHS*RING_ALBEDOS*2*RING_PAIRS*RING_MODES*4)
#define DEST_SPIN .94f
#define DISK_OUTER_RADIUS 58

#define DUST_RADII 25
#define DUST_ANGLES 9
#define DUST_TILE 12
#define SKY_USE_DUST_TILES 1u
#define SKY_BEFORE_HULL 2u
typedef struct DustTileInfo { unsigned int segments; int cells[14]; } DustTileInfo;
#define DUST_SUB 8
#define DUST_DISTANCE_WIDTH (42*DUST_SUB+1)
#define DUST_DISTANCE_HEIGHT (14*DUST_SUB+1)

#define NECK_HALF_UNITS 1.05
#define NECK_HALF_LENGTH ((float)NECK_HALF_UNITS)

#define PASSAGE_ANGLE_STEPS 65536

typedef struct PassageOptics {
    float exterior, critical, criticalTail, padding;
    float rf[32 * 8 * 16];
    float angle[PASSAGE_ANGLE_STEPS + 1];
} PassageOptics;

#define PATH_BYTES 64

// 每步 0.045 弧度，最多 576 步，总转角小于九个半圈。
#define DISK_IMAGE_ORDERS 9
#define CANOPY_PROBE (6*(1+DISK_IMAGE_ORDERS))
