# UTC time of L1B soundings: TAI seconds since 1993 (`sounding_time_tai93`) converted to
# UTC seconds since 1970 with the IERS leap seconds, for L1B files without time strings.

"""Zero of the TAI93 time scale (UTC): the OCO L1B counts TAI seconds, leap seconds included, from this instant."""
const TAI93_EPOCH = Dates.DateTime(1993, 1, 1)
"""
TAI − UTC in s from each UTC day on, since `TAI93_EPOCH`: the leap-second list
of the IERS (Bulletin C; `leap-seconds.list` of the IANA time zone database,
checked 2026-12-23). The last entry holds until the IERS announces another leap
second; append it here then.
"""
const TAI_MINUS_UTC_S = (Dates.DateTime(1993, 1, 1) => 27, Dates.DateTime(1993, 7, 1) => 28, Dates.DateTime(1994, 7, 1) => 29,
                         Dates.DateTime(1996, 1, 1) => 30, Dates.DateTime(1997, 7, 1) => 31, Dates.DateTime(1999, 1, 1) => 32,
                         Dates.DateTime(2006, 1, 1) => 33, Dates.DateTime(2009, 1, 1) => 34, Dates.DateTime(2012, 7, 1) => 35,
                         Dates.DateTime(2015, 7, 1) => 36, Dates.DateTime(2017, 1, 1) => 37)

"""Leap seconds counted by TAI93 for each entry of `TAI_MINUS_UTC_S`: those since `TAI93_EPOCH`."""
leap_seconds_since_1993(entry) = last(entry) - last(first(TAI_MINUS_UTC_S))

"""
    tai93_to_unix_seconds(tai93)

UTC seconds since 1970-01-01 (POSIX, no leap seconds) of `tai93` TAI seconds
since `TAI93_EPOCH`; NaN for a missing time or one before that epoch. As for
the L1B time strings (`unix_seconds`), a time within a leap second is stored
as the following second.
"""
function tai93_to_unix_seconds(tai93::Real)
    tai93 >= 0 || return NaN
    since_1993(day) = Dates.datetime2unix(day) - Dates.datetime2unix(TAI93_EPOCH)
    entry = TAI_MINUS_UTC_S[findlast(e -> tai93 >= since_1993(first(e)) + leap_seconds_since_1993(e), TAI_MINUS_UTC_S)]
    # Within a leap second the earlier entry holds, which gives the first second of the next day.
    return tai93 - leap_seconds_since_1993(entry) + Dates.datetime2unix(TAI93_EPOCH)
end

"""
    sounding_unix_seconds(time_strings, tai93)

The product's `time` on the L1B sounding grid: from the L1B time strings, or
from `tai93` for a file without them (`nothing`); `nothing` without either.
"""
sounding_unix_seconds(time_strings, tai93) = map(unix_seconds, time_strings)
sounding_unix_seconds(::Nothing, tai93) = map(tai93_to_unix_seconds, tai93)
sounding_unix_seconds(::Nothing, ::Nothing) = nothing
