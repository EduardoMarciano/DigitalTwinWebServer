package br.com.eduardo.marciano.meneses.digital_twin_web_server.configuration

import spock.lang.Specification
import spock.lang.Unroll

class ApplicationConfigurationPropertiesUnit extends Specification {

	@Unroll
	def "accepts valid cache enabled=#enabled with implementation=#implementation"() {
		when:
		new ApplicationConfigurationProperties.Cache(enabled, implementation)

		then:
		noExceptionThrown()

		where:
		enabled | implementation
		true    | "hibernate_second_level_cache"
		false   | "none"
	}

	@Unroll
	def "rejects cache enabled=#enabled with implementation=#implementation"() {
		when:
		new ApplicationConfigurationProperties.Cache(enabled, implementation)

		then:
		IllegalArgumentException exception = thrown()
		exception.message.contains("must be ${expectedImplementation}")

		where:
		enabled | implementation                  | expectedImplementation
		true    | "none"                          | "hibernate_second_level_cache"
		false   | "hibernate_second_level_cache"  | "none"
	}
}
