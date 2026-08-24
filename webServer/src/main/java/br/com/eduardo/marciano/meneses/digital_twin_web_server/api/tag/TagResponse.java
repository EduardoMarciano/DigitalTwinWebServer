package br.com.eduardo.marciano.meneses.digital_twin_web_server.api.tag;

import java.util.Set;

public record TagResponse(
		Long id,
		String name,
		Set<Long> articlesIds) {
}
