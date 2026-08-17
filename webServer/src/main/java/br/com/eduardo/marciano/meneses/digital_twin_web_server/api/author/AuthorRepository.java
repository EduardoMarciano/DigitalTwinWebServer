package br.com.eduardo.marciano.meneses.digital_twin_web_server.api.author;

import org.jspecify.annotations.NonNull;
import org.springframework.data.jpa.repository.JpaRepository;

public interface AuthorRepository extends JpaRepository<@NonNull Author, @NonNull Long> {
}
