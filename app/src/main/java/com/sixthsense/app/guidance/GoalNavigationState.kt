package com.sixthsense.app.guidance

import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Optional offline walking destination (supports shared Android geo: URIs,
 * e.g. from Google Maps / Organic Maps / OsmAnd, with zero cloud SDKs).
 */
data class NavigationGoal(
    val label: String,
    val targetLat: Double? = null,
    val targetLon: Double? = null,
    val fixedBearingDeg: Float? = null,
    val remainingDistanceM: Float? = null
)

/**
 * Pure-Kotlin spherical geometry and offline geo: URI parsing helpers.
 */
object CompassGeoMath {
    private const val EARTH_RADIUS_M = 6_371_000.0

    fun distanceMeters(fromLat: Double, fromLon: Double, toLat: Double, toLon: Double): Float {
        val dLat = Math.toRadians(toLat - fromLat)
        val dLon = Math.toRadians(toLon - fromLon)
        val lat1 = Math.toRadians(fromLat)
        val lat2 = Math.toRadians(toLat)

        val a = sin(dLat / 2) * sin(dLat / 2) +
            cos(lat1) * cos(lat2) * sin(dLon / 2) * sin(dLon / 2)
        val c = 2 * atan2(sqrt(a), sqrt((1.0 - a).coerceAtLeast(0.0)))
        return (EARTH_RADIUS_M * c).toFloat()
    }

    fun bearingDegrees(fromLat: Double, fromLon: Double, toLat: Double, toLon: Double): Float {
        val lat1 = Math.toRadians(fromLat)
        val lat2 = Math.toRadians(toLat)
        val dLon = Math.toRadians(toLon - fromLon)
        val y = sin(dLon) * cos(lat2)
        val x = cos(lat1) * sin(lat2) - sin(lat1) * cos(lat2) * cos(dLon)
        val deg = Math.toDegrees(atan2(y, x))
        return ((deg + 360.0) % 360.0).toFloat()
    }

    /**
     * Returns signed shortest turn angle in [-180, +180]:
     * negative = turn LEFT, positive = turn RIGHT.
     */
    fun normalizeAngleDelta(targetBearingDeg: Float, currentHeadingDeg: Float): Float {
        var delta = (targetBearingDeg - currentHeadingDeg) % 360f
        if (delta > 180f) delta -= 360f
        if (delta < -180f) delta += 360f
        return delta
    }

    /**
     * Parses `geo:lat,lon?q=...` or `google.navigation:q=lat,lon` offline without network access.
     */
    fun parseGeoUri(rawUri: String): NavigationGoal? {
        val trimmed = rawUri.trim()
        val coordRegex = when {
            trimmed.startsWith("geo:", ignoreCase = true) -> Regex("""^geo:(-?\d+(?:\.\d+)?),(-?\d+(?:\.\d+)?)""")
            trimmed.startsWith("google.navigation:", ignoreCase = true) -> Regex("""q=(-?\d+(?:\.\d+)?),(-?\d+(?:\.\d+)?)""")
            else -> return null
        }
        val match = coordRegex.find(trimmed) ?: return null
        val lat = match.groupValues[1].toDoubleOrNull() ?: return null
        val lon = match.groupValues[2].toDoubleOrNull() ?: return null
        if (lat !in -90.0..90.0 || lon !in -180.0..180.0) return null

        val label = Regex("""\(([^)]+)\)""").find(trimmed)?.groupValues?.getOrNull(1)
            ?.let { raw ->
                try {
                    java.net.URLDecoder.decode(raw, "UTF-8")
                } catch (_: Throwable) {
                    raw.replace('+', ' ')
                }
            }
            ?.trim()
            ?.takeIf { it.isNotBlank() }
            ?: String.format("Pin %.4f, %.4f", lat, lon)

        return NavigationGoal(label = label, targetLat = lat, targetLon = lon)
    }
}
